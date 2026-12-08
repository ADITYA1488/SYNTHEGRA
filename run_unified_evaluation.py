
import json
from pathlib import Path

from evaluation.failures import analyze_dataset
from evaluation.metrics import evaluate_records
from evaluation.recommendations import generate_recommendations


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_DIR / "reports"

INPUTS = {
    "baseline": PROJECT_DIR / "baseline_predictions.jsonl",
    "finetuned": PROJECT_DIR / "finetuned_model.jsonl",
}


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    if not records:
        raise ValueError(f"No records found in {path.name}")

    ids = [str(record["id"]) for record in records]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs found in {path.name}")

    return records


def validate_alignment(
    baseline: list[dict],
    finetuned: list[dict],
) -> None:
    baseline_ids = [str(record["id"]) for record in baseline]
    finetuned_ids = [str(record["id"]) for record in finetuned]

    if len(baseline_ids) != len(finetuned_ids):
        raise ValueError(
            "Dataset alignment failed: record counts differ "
            f"(baseline={len(baseline_ids)}, "
            f"finetuned={len(finetuned_ids)})."
        )

    if baseline_ids != finetuned_ids:
        for index, (base_id, fine_id) in enumerate(
            zip(baseline_ids, finetuned_ids)
        ):
            if base_id != fine_id:
                raise ValueError(
                    "Dataset alignment failed: first ID mismatch "
                    f"at index {index}: baseline={base_id}, "
                    f"finetuned={fine_id}."
                )

        raise ValueError("Dataset alignment failed.")


def save_json(data: dict, path: Path) -> None:
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    baseline_records = load_records(INPUTS["baseline"])
    finetuned_records = load_records(INPUTS["finetuned"])

    validate_alignment(baseline_records, finetuned_records)

    print(
        f"Dataset alignment passed: "
        f"{len(baseline_records)} matching records."
    )

    results = {}

    for model_name, path in INPUTS.items():
        print(f"\nEvaluating {model_name}: {path.name}")

        records = (
            baseline_records
            if model_name == "baseline"
            else finetuned_records
        )

        # 1. Evaluation metrics
        metrics = evaluate_records(records)

        # 2. Failure intelligence
        failure_report = analyze_dataset(records)

        failure_output = (
            REPORT_DIR / f"failure_analysis_{model_name}.json"
        )
        save_json(failure_report, failure_output)

        print(
            f"Failure intelligence: "
            f"{failure_report['records_with_hard_failures']} records "
            f"with hard failures; "
            f"{failure_report['records_with_warnings']} with warnings."
        )
        print(f"Failure report saved: {failure_output}")

        # 3. Improvement recommendations
        recommendation_data = generate_recommendations(
            failure_report
        )

        recommendation_report = {
            "experiment": "SYNTHEGRA improvement recommendations v1",
            "model": model_name,
            "source_file": path.name,
            **recommendation_data,
        }

        recommendation_output = (
            REPORT_DIR / f"recommendations_{model_name}.json"
        )
        save_json(recommendation_report, recommendation_output)

        print(
            f"Recommendations generated: "
            f"{recommendation_data['total_recommendations']}"
        )

        for recommendation in recommendation_data["recommendations"]:
            print(
                f"  [{recommendation['priority'].upper()}] "
                f"{recommendation['title']} "
                f"({recommendation['affected_records']} records)"
            )

        print(f"Recommendation report saved: {recommendation_output}")

        # 4. Existing evaluation report
        report = {
            "experiment": "SYNTHEGRA unified evaluation v2",
            "model": model_name,
            "source_file": path.name,
            "metrics": metrics,
        }

        output = REPORT_DIR / f"evaluation_v2_{model_name}.json"
        save_json(report, output)

        results[model_name] = metrics

        print(json.dumps(metrics, indent=2))
        print(f"Saved: {output}")

    # 5. Existing model comparison
    comparison = {
        "experiment": "SYNTHEGRA unified evaluation v2",
        "baseline": results["baseline"],
        "finetuned": results["finetuned"],
    }

    comparison_path = REPORT_DIR / "evaluation_v2_comparison.json"
    save_json(comparison, comparison_path)

    print(f"\nComparison saved: {comparison_path}")
    print("\nUNIFIED EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
