
import csv
import json
import re
from pathlib import Path
from collections import Counter
OTHER = "__OTHER__"
PROJECT_DIR = Path(__file__).resolve().parent

FILES = {
    "baseline": PROJECT_DIR / "baseline_predictions.jsonl",
    "finetuned": PROJECT_DIR / "finetuned_model.jsonl",
}

OUTPUT = PROJECT_DIR / "reports" / "exp003_classification_report.json"
INVALID = "__INVALID__"


def normalize(value):
    return str(value).strip().lower()


def parse_prediction(raw):
    raw = str(raw).strip()

    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    return None


def load_records(path):
    with path.open("r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    result = {str(record["id"]): record for record in records}

    if len(result) != len(records):
        raise ValueError(f"Duplicate IDs in {path.name}")

    return result



def evaluate_classification(records, expected_field, predicted_field):
    actual = []
    predicted = []

    expected_labels = sorted({
        normalize(record[expected_field])
        for record in records.values()
    })

    expected_set = set(expected_labels)

    invalid_count = 0
    out_of_taxonomy_count = 0

    for record in records.values():
        true_label = normalize(record[expected_field])
        parsed = parse_prediction(record["prediction"])

        if parsed is None:
            predicted_label = OTHER
            invalid_count += 1
        else:
            value = parsed.get(predicted_field)

            if value is None or not str(value).strip():
                predicted_label = OTHER
                invalid_count += 1
            else:
                predicted_label = normalize(value)

                if predicted_label not in expected_set:
                    predicted_label = OTHER
                    out_of_taxonomy_count += 1

        actual.append(true_label)
        predicted.append(predicted_label)

    matrix_columns = expected_labels + [OTHER]

    matrix = {
        label: {column: 0 for column in matrix_columns}
        for label in expected_labels
    }

    for true_label, predicted_label in zip(actual, predicted):
        matrix[true_label][predicted_label] += 1

    class_metrics = {}

    for label in expected_labels:
        tp = sum(
            1 for a, p in zip(actual, predicted)
            if a == label and p == label
        )

        fp = sum(
            1 for a, p in zip(actual, predicted)
            if a != label and p == label
        )

        fn = sum(
            1 for a, p in zip(actual, predicted)
            if a == label and p != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_metrics[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": actual.count(label),
        }

    total = len(actual)
    correct = sum(a == p for a, p in zip(actual, predicted))

    macro = {
        metric: round(
            sum(class_metrics[label][metric] for label in expected_labels)
            / len(expected_labels), 4
        )
        for metric in ("precision", "recall", "f1_score")
    }

    weighted = {
        metric: round(
            sum(
                class_metrics[label][metric]
                * class_metrics[label]["support"]
                for label in expected_labels
            ) / total, 4
        )
        for metric in ("precision", "recall", "f1_score")
    }

    return {
        "total_examples": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "invalid_predictions": invalid_count,
        "out_of_taxonomy_predictions": out_of_taxonomy_count,
        "labels": expected_labels,
        "per_class": class_metrics,
        "macro_average": macro,
        "weighted_average": weighted,
        "confusion_matrix": matrix,
    }



def main():
    print("Loading prediction artifacts...")

    baseline = load_records(FILES["baseline"])
    finetuned = load_records(FILES["finetuned"])

    if len(baseline) != 4016 or len(finetuned) != 4016:
        raise ValueError("Expected exactly 4016 records per model.")

    if set(baseline) != set(finetuned):
        raise ValueError("Baseline and fine-tuned IDs do not match.")

    for example_id in baseline:
        for field in (
            "expected_category",
            "expected_intent",
            "instruction",
        ):
            if baseline[example_id].get(field) != finetuned[example_id].get(field):
                raise ValueError(
                    f"Dataset mismatch: ID {example_id}, field {field}"
                )

    print("Verified 4016 aligned test examples.")

    report = {
        "experiment": "EXP-003",
        "description": "Per-class classification evaluation",
        "test_examples": 4016,
        "invalid_prediction_policy": (
            "Unparseable or missing classification fields are counted "
            "as __INVALID__ predictions."
        ),
        "models": {},
    }

    for model_name, records in (
        ("baseline", baseline),
        ("finetuned", finetuned),
    ):
        print(f"\nEvaluating {model_name}...")

        report["models"][model_name] = {
            "category": evaluate_classification(
                records, "expected_category", "category"
            ),
            "intent": evaluate_classification(
                records, "expected_intent", "intent"
            ),
        }

        for task in ("category", "intent"):
            result = report["models"][model_name][task]
            print(
                f"{task}: accuracy={result['accuracy']:.4f}, "
                f"invalid={result['invalid_predictions']}"
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(f"\nReport saved: {OUTPUT}")
    print("EXP-003 evaluation complete.")


if __name__ == "__main__":
    main()
