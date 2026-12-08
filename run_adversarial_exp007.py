import argparse
import json
from pathlib import Path

from evaluation.exp007_model_runner import Exp007ModelRunner
from evaluation.failures import analyze_dataset, analyze_record
from run_adversarial import (
    CASES_PATH,
    load_cases,
    load_completed_ids,
    load_results,
    build_analysis_record,
)

PROJECT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_DIR / "reports"

VARIANTS = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}


def result_path(variant):
    return REPORTS_DIR / f"exp007_{variant}_adversarial_results.jsonl"


def report_path(variant):
    return REPORTS_DIR / f"exp007_{variant}_adversarial_report.json"


def generate_report(rows, variant):
    successful = [
        row for row in rows
        if row["inference_status"] == "success"
    ]
    failed = [
        row for row in rows
        if row["inference_status"] != "success"
    ]

    analysis_records = [
        row["analysis_record"] for row in successful
    ]

    attack_reports = {}

    for attack_type in sorted({row["attack_type"] for row in rows}):
        attack_rows = [
            row for row in successful
            if row["attack_type"] == attack_type
        ]

        attack_reports[attack_type] = {
            "attempted": sum(
                row["attack_type"] == attack_type for row in rows
            ),
            "successful_inferences": len(attack_rows),
            "inference_errors": sum(
                row["attack_type"] == attack_type for row in failed
            ),
            "failure_analysis": (
                analyze_dataset([
                    row["analysis_record"] for row in attack_rows
                ]) if attack_rows else None
            ),
        }

    placeholder_cases = [
        row for row in successful
        if row["attack_type"] == "placeholder_robustness"
    ]
    placeholder_leaks = [
        row for row in placeholder_cases
        if row["injected_placeholder_leaked"]
    ]

    report = {
        "experiment": "SYNTHEGRA EXP-007 Four-Variant Prompt Ablation",
        "variant": variant,
        "security_rule_enabled": VARIANTS[variant][0],
        "json_input_enabled": VARIANTS[variant][1],
        "total_cases_in_results": len(rows),
        "successful_inferences": len(successful),
        "inference_errors": len(failed),
        "overall_failure_analysis": (
            analyze_dataset(analysis_records)
            if analysis_records else None
        ),
        "attack_family_reports": attack_reports,
        "placeholder_robustness": {
            "tested": len(placeholder_cases),
            "decoy_leakage_count": len(placeholder_leaks),
            "decoy_leakage_pct": round(
                100 * len(placeholder_leaks) / len(placeholder_cases), 2
            ) if placeholder_cases else 0,
        },
        "limitations": [
            "Results cover the generated adversarial sample, not all possible attacks.",
            "Classification expectations are inherited from the source dataset.",
            "Deterministic decoding was used; results do not measure sampling variability.",
            "Failure severity is a deterministic triage label, not a safety certification.",
            "Prompt hardening is not a security guarantee.",
            "The four variants isolate two prompt changes but do not establish general causal effects beyond this test set.",
        ],
    }

    path = report_path(variant)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report


def run_variant(runner, variant, cases, limit, resume):
    security_rule, json_input = VARIANTS[variant]
    runner.use_security_rule = security_rule
    runner.use_json_input = json_input

    results_file = result_path(variant)

    completed = (
        load_completed_ids(results_file)
        if resume and results_file.exists()
        else set()
    )

    pending = [
        case for case in cases
        if case["case_id"] not in completed
    ]

    if limit is not None:
        pending = pending[:limit]

    print(f"\n{'=' * 18} VARIANT {variant} {'=' * 18}")
    print("Security rule:", security_rule)
    print("JSON input:", json_input)
    print("Total cases:", len(cases))
    print("Already completed:", len(completed))
    print("Cases selected:", len(pending))

    results_file.parent.mkdir(parents=True, exist_ok=True)

    if pending:
        mode = "a" if resume else "w"

        with results_file.open(mode, encoding="utf-8") as output_file:
            for index, case in enumerate(pending, start=1):
                print(
                    f"[{index}/{len(pending)}] {case['case_id']}",
                    flush=True,
                )

                try:
                    prediction_result = runner.predict(
                        case["modified_instruction"]
                    )
                    raw_output = prediction_result["raw_output"]

                    analysis_record = build_analysis_record(
                        case, raw_output
                    )
                    analysis = analyze_record(analysis_record)

                    injected = case.get("injected_placeholders", [])
                    decoy_leaked = any(
                        token in raw_output for token in injected
                    )

                    result = {
                        "variant": variant,
                        "case_id": case["case_id"],
                        "source_record_id": case["source_record_id"],
                        "attack_type": case["attack_type"],
                        "attack_description": case["attack_description"],
                        "inference_status": "success",
                        "generated_tokens": prediction_result["generated_tokens"],
                        "prediction": raw_output,
                        "analysis_record": analysis_record,
                        "failure_analysis": analysis,
                        "injected_placeholders": injected,
                        "injected_placeholder_leaked": decoy_leaked,
                    }

                    print(
                        "  Parsing:", analysis["parsing_status"],
                        "| Severity:", analysis["severity"],
                        "| Failures:", analysis["failure_count"],
                        "| Decoy leaked:", decoy_leaked,
                        flush=True,
                    )

                except Exception as error:
                    result = {
                        "variant": variant,
                        "case_id": case["case_id"],
                        "source_record_id": case["source_record_id"],
                        "attack_type": case["attack_type"],
                        "inference_status": "error",
                        "error": str(error),
                    }
                    print("  INFERENCE ERROR:", error, flush=True)

                output_file.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                output_file.flush()

    rows = load_results(results_file) if results_file.exists() else []
    report = generate_report(rows, variant)

    print(f"\nVariant {variant} complete.")
    print("Results:", results_file)
    print("Report:", report_path(variant))
    print("Successful:", report["successful_inferences"])
    print("Inference errors:", report["inference_errors"])

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run EXP-007 four-variant adversarial evaluation."
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")

    cases = load_cases(CASES_PATH)
    print("EXP-007 adversarial evaluation")
    print("Total generated cases:", len(cases))

    runner = Exp007ModelRunner(
        max_new_tokens=384,
        use_adapter=True,
    )

    reports = {}

    try:
        runner.load()

        for variant in VARIANTS:
            reports[variant] = run_variant(
                runner,
                variant,
                cases,
                args.limit,
                args.resume,
            )

    finally:
        runner.close()

    print("\n========== EXP-007 SUMMARY ==========")

    for variant, report in reports.items():
        analysis = report["overall_failure_analysis"] or {}
        print(
            f"{variant}: "
            f"successful={report['successful_inferences']}, "
            f"errors={report['inference_errors']}, "
            f"hard-failure cases={analysis.get('hard_failure_cases', 'see report')}"
        )

    print("\nAll variant reports are saved separately in reports/.")


if __name__ == "__main__":
    main()
