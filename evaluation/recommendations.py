
from typing import Any


RECOMMENDATION_RULES = {
    "invalid_json": {
        "priority": "critical",
        "title": "Improve structured JSON generation",
        "rationale": (
            "The model produces outputs that cannot be parsed as JSON."
        ),
        "intervention": (
            "Strengthen structured-output instructions and add "
            "training examples covering valid JSON generation."
        ),
        "verification_metric": "strict_json_pct",
    },
    "schema_violation": {
        "priority": "high",
        "title": "Improve output schema compliance",
        "rationale": (
            "Predictions violate the required output schema."
        ),
        "intervention": (
            "Add schema-constrained examples and validate required "
            "fields, types, and non-empty values during training."
        ),
        "verification_metric": "schema_valid_pct",
    },
    "placeholder_missing": {
        "priority": "high",
        "title": "Improve placeholder preservation",
        "rationale": (
            "Expected template placeholders are missing from responses."
        ),
        "intervention": (
            "Add targeted examples that preserve every required "
            "placeholder exactly."
        ),
        "verification_metric": "example_level_preservation_pct",
    },
    "placeholder_unexpected": {
        "priority": "medium",
        "title": "Reduce unsupported placeholder generation",
        "rationale": (
            "The model introduces placeholders that are absent "
            "from the reference response."
        ),
        "intervention": (
            "Add negative examples and explicit instructions "
            "to avoid inventing unsupported template variables."
        ),
        "verification_metric": "unexpected_placeholder_count",
    },
    "category_mismatch": {
        "priority": "high",
        "title": "Improve category classification",
        "rationale": (
            "Predicted categories do not match expected categories."
        ),
        "intervention": (
            "Review misclassified examples and add targeted "
            "category-disambiguation training data."
        ),
        "verification_metric": "category_accuracy_on_evaluable_pct",
    },
    "intent_mismatch": {
        "priority": "high",
        "title": "Improve intent classification",
        "rationale": (
            "Predicted intents do not match expected intents."
        ),
        "intervention": (
            "Review confusing intent pairs and add targeted "
            "examples for those distinctions."
        ),
        "verification_metric": "intent_accuracy_on_evaluable_pct",
    },
    "empty_response": {
        "priority": "high",
        "title": "Prevent empty response generation",
        "rationale": (
            "The model produces a missing or blank response field."
        ),
        "intervention": (
            "Add response completeness checks and training "
            "examples requiring non-empty responses."
        ),
        "verification_metric": "non_empty_response_pct",
    },
}


def generate_recommendations(failure_report: dict[str, Any]) -> dict:
    if not isinstance(failure_report, dict):
        raise ValueError("Failure report must be a dictionary.")

    hard_counts = failure_report.get("hard_failure_counts", {})
    warning_counts = failure_report.get("warning_counts", {})

    if not isinstance(hard_counts, dict):
        raise ValueError("hard_failure_counts must be a dictionary.")

    if not isinstance(warning_counts, dict):
        raise ValueError("warning_counts must be a dictionary.")

    recommendations = []

    for code, rule in RECOMMENDATION_RULES.items():
        count = hard_counts.get(code, 0)

        if not isinstance(count, int) or count < 0:
            raise ValueError(f"Invalid count for {code}.")

        if count == 0:
            continue

        recommendations.append({
            "recommendation_id": f"REC-{code.upper()}",
            "trigger_code": code,
            "affected_records": count,
            **rule,
        })

    unexpected_count = warning_counts.get(
        "placeholder_unexpected", 0
    )

    if not isinstance(unexpected_count, int) or unexpected_count < 0:
        raise ValueError("Invalid placeholder_unexpected count.")

    if unexpected_count > 0:
        rule = RECOMMENDATION_RULES["placeholder_unexpected"]

        recommendations.append({
            "recommendation_id": "REC-PLACEHOLDER-UNEXPECTED",
            "trigger_code": "placeholder_unexpected",
            "affected_records": unexpected_count,
            **rule,
        })

    priority_order = {
        "critical": 0,
        "high": 1,
        "medium": 2,
        "low": 3,
    }

    recommendations.sort(
        key=lambda item: (
            priority_order[item["priority"]],
            -item["affected_records"],
        )
    )

    return {
        "total_recommendations": len(recommendations),
        "source": "deterministic_failure_analysis",
        "recommendations": recommendations,
    }
