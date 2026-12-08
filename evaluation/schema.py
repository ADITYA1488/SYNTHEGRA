
from typing import Any

REQUIRED_FIELDS = {"category", "intent", "response"}


def validate_prediction_schema(
    parsed: Any,
) -> tuple[bool, list[str]]:
    """
    Validate the structure of a parsed model prediction.

    Returns:
        (is_valid, errors)
    """
    errors = []

    if not isinstance(parsed, dict):
        return False, ["Prediction must be a JSON object."]

    actual_fields = set(parsed.keys())

    missing = REQUIRED_FIELDS - actual_fields
    extra = actual_fields - REQUIRED_FIELDS

    if missing:
        errors.append(
            f"Missing required fields: {', '.join(sorted(missing))}"
        )

    if extra:
        errors.append(
            f"Unexpected fields: {', '.join(sorted(extra))}"
        )

    for field in REQUIRED_FIELDS & actual_fields:
        if not isinstance(parsed[field], str):
            errors.append(f"Field '{field}' must be a string.")
        elif not parsed[field].strip():
            errors.append(f"Field '{field}' cannot be empty.")

    return len(errors) == 0, errors
