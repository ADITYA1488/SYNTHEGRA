
from collections import Counter
from typing import Any

from evaluation.parsing import parse_prediction
from evaluation.schema import validate_prediction_schema
from evaluation.placeholders import evaluate_placeholder_preservation


def normalize(value: Any) -> str:
    return str(value).strip().lower()


def validate_record_fields(records: list[dict]) -> None:
    required_fields = {
        "prediction",
        "expected_category",
        "expected_intent",
        "expected_response",
    }

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a JSON object.")

        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"Record {index} is missing required fields: "
                f"{sorted(missing)}"
            )

        for field in required_fields:
            if record[field] is None:
                raise ValueError(
                    f"Record {index} has null value for '{field}'."
                )


def evaluate_records(records: list[dict]) -> dict:
    if not records:
        raise ValueError("Cannot evaluate an empty dataset.")

    validate_record_fields(records)

    parsing_counts = Counter()
    schema_counts = Counter()

    category_correct = 0
    intent_correct = 0
    category_evaluable = 0
    intent_evaluable = 0
    response_exact_matches = 0

    expected_responses = []
    predicted_responses = []

    for record in records:
        parsed, status = parse_prediction(record["prediction"])
        parsing_counts[status] += 1

        expected_response = str(record["expected_response"])
        predicted_response = None

        if isinstance(parsed, dict):
            response = parsed.get("response")

            if isinstance(response, str):
                predicted_response = response

                if normalize(expected_response) == normalize(
                    predicted_response
                ):
                    response_exact_matches += 1

        expected_responses.append(expected_response)
        predicted_responses.append(predicted_response)

        if parsed is None:
            continue

        schema_valid, _ = validate_prediction_schema(parsed)

        if schema_valid:
            schema_counts[f"{status}_schema_valid"] += 1

        if not isinstance(parsed, dict):
            continue

        category = parsed.get("category")
        intent = parsed.get("intent")

        if isinstance(category, str) and category.strip():
            category_evaluable += 1

            if normalize(category) == normalize(
                record["expected_category"]
            ):
                category_correct += 1

        if isinstance(intent, str) and intent.strip():
            intent_evaluable += 1

            if normalize(intent) == normalize(
                record["expected_intent"]
            ):
                intent_correct += 1

    def percentage(numerator: int, denominator: int) -> float:
        return (
            round(100 * numerator / denominator, 2)
            if denominator else 0.0
        )

    strict_schema = schema_counts["strict_schema_valid"]
    recovered_schema = schema_counts["recovered_schema_valid"]

    placeholder_metrics = evaluate_placeholder_preservation(
        expected_responses,
        predicted_responses,
    )

    return {
        "total_examples": len(records),

        "parsing": {
            "strict_json_count": parsing_counts["strict"],
            "strict_json_pct": percentage(
                parsing_counts["strict"], len(records)
            ),
            "recovered_json_count": parsing_counts["recovered"],
            "recovered_json_pct": percentage(
                parsing_counts["recovered"], len(records)
            ),
            "invalid_count": parsing_counts["invalid"],
            "invalid_pct": percentage(
                parsing_counts["invalid"], len(records)
            ),
        },

        "schema": {
            "strict_schema_valid_count": strict_schema,
            "strict_schema_valid_pct": percentage(
                strict_schema, len(records)
            ),
            "recovered_schema_valid_count": recovered_schema,
            "recovered_schema_valid_pct": percentage(
                recovered_schema, len(records)
            ),
            "total_schema_valid_count": (
                strict_schema + recovered_schema
            ),
            "total_schema_valid_pct": percentage(
                strict_schema + recovered_schema, len(records)
            ),
        },

        "classification": {
            "category_correct": category_correct,
            "category_evaluable": category_evaluable,
            "category_accuracy_pct": percentage(
                category_correct, len(records)
            ),
            "category_accuracy_on_evaluable_pct": percentage(
                category_correct, category_evaluable
            ),
            "intent_correct": intent_correct,
            "intent_evaluable": intent_evaluable,
            "intent_accuracy_pct": percentage(
                intent_correct, len(records)
            ),
            "intent_accuracy_on_evaluable_pct": percentage(
                intent_correct, intent_evaluable
            ),
        },

        "response_quality": {
            "response_exact_matches": response_exact_matches,
            "response_exact_match_pct": percentage(
                response_exact_matches, len(records)
            ),
        },

        "placeholders": placeholder_metrics,
    }
