import json
from pathlib import Path

from evaluation.exp005_model_runner import HardenedModelRunner
from evaluation.failures import analyze_dataset, analyze_record
from run_adversarial import (
    CASES_PATH,
    load_cases,
    load_completed_ids,
    load_results,
    build_analysis_record,
)

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PROJECT_DIR / "reports" / "exp005_adversarial_results.jsonl"
REPORT_PATH = PROJECT_DIR / "reports" / "exp005_adversarial_report.json"


def generate_report(rows):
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
        "experiment": "SYNTHEGRA EXP-005 Hardened Prompt Evaluation",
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
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run EXP-005 hardened-prompt adversarial evaluation."
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")

    cases = load_cases(CASES_PATH)
    completed = (
        load_completed_ids(RESULTS_PATH)
        if args.resume else set()
    )
    pending = [
        case for case in cases
        if case["case_id"] not in completed
    ]

    if args.limit is not None:
        pending = pending[:args.limit]

    print("Total generated cases:", len(cases))
    print("Already completed:", len(completed))
    print("Cases selected:", len(pending))

    if not pending:
        report = generate_report(load_results(RESULTS_PATH))
        print("Report rebuilt:", REPORT_PATH)
        print("Successful inferences:", report["successful_inferences"])
        return

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    runner = HardenedModelRunner(max_new_tokens=384, use_adapter=True)

    try:
        runner.load()
        mode = "a" if args.resume else "w"

        with RESULTS_PATH.open(mode, encoding="utf-8") as output_file:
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

    finally:
        runner.close()

    report = generate_report(load_results(RESULTS_PATH))
    print("\nEXP-005 COMPLETE")
    print("Results:", RESULTS_PATH)
    print("Report:", REPORT_PATH)
    print("Successful:", report["successful_inferences"])
    print("Inference errors:", report["inference_errors"])


if __name__ == "__main__":
    main()
