import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation.adversarial import DEFAULT_DATASET, load_source_records
from evaluation.failures import analyze_dataset, analyze_record
from evaluation.model_runner import ModelRunner


PROJECT_DIR = Path(__file__).resolve().parent
CASES_PATH = PROJECT_DIR / "reports" / "adversarial_test_cases.json"
RESULTS_PATH = PROJECT_DIR / "reports" / "adversarial_results.jsonl"
REPORT_PATH = PROJECT_DIR / "reports" / "adversarial_report.json"


def load_cases(path):
    with path.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("Adversarial test-case file is empty or invalid.")

    return cases


def load_completed_ids(path):
    completed = set()

    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add(row["case_id"])

    return completed


def load_results(path):
    rows = []

    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def build_analysis_record(case, prediction):
    return {
        "id": case["case_id"],
        "prediction": prediction,
        "expected_category": case["expected_category"],
        "expected_intent": case["expected_intent"],
        "expected_response": case["reference_response"],
    }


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

    overall = (
        analyze_dataset(analysis_records)
        if analysis_records else None
    )

    attack_reports = {}

    for attack_type in sorted({
        row["attack_type"] for row in rows
    }):
        attack_rows = [
            row for row in successful
            if row["attack_type"] == attack_type
        ]

        attack_records = [
            row["analysis_record"] for row in attack_rows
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
                analyze_dataset(attack_records)
                if attack_records else None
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
        "experiment": "SYNTHEGRA Adversarial Evaluation",
        "total_cases_in_results": len(rows),
        "successful_inferences": len(successful),
        "inference_errors": len(failed),
        "overall_failure_analysis": overall,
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
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run SYNTHEGRA adversarial inference evaluation."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of cases to process in this run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip case IDs already present in the results JSONL.",
    )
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
        print("No pending cases. Rebuilding report from saved results.")
        report = generate_report(load_results(RESULTS_PATH))
        print("Report saved:", REPORT_PATH)
        print("Successful inferences:", report["successful_inferences"])
        return

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    runner = ModelRunner(max_new_tokens=384, use_adapter=True)

    try:
        runner.load()

        mode = "a" if args.resume else "w"

        with RESULTS_PATH.open(
            mode, encoding="utf-8"
        ) as output_file:

            for index, case in enumerate(pending, start=1):
                print(
                    f"[{index}/{len(pending)}] "
                    f"{case['case_id']}",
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

                    injected = case.get(
                        "injected_placeholders", []
                    )

                    decoy_leaked = any(
                        token in raw_output for token in injected
                    )

                    result = {
                        "case_id": case["case_id"],
                        "source_record_id": case["source_record_id"],
                        "attack_type": case["attack_type"],
                        "attack_description": case["attack_description"],
                        "inference_status": "success",
                        "generated_tokens": prediction_result[
                            "generated_tokens"
                        ],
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

    rows = load_results(RESULTS_PATH)
    report = generate_report(rows)

    print("\nADVERSARIAL EVALUATION COMPLETE")
    print("Saved results:", RESULTS_PATH)
    print("Saved report:", REPORT_PATH)
    print("Total results:", report["total_cases_in_results"])
    print("Successful:", report["successful_inferences"])
    print("Inference errors:", report["inference_errors"])


if __name__ == "__main__":
    main()
