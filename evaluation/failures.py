
from collections import Counter
from typing import Any

from evaluation.parsing import parse_prediction
from evaluation.schema import validate_prediction_schema
from evaluation.placeholders import extract_placeholders


HARD_FAILURE_CODES = {
    "invalid_json",
    "schema_violation",
    "category_mismatch",
    "intent_mismatch",
    "empty_response",
    "placeholder_missing",
}

WARNING_CODES = {
    "non_strict_json",
    "placeholder_unexpected",
}


def normalize(value: Any) -> str:
    return str(value).strip().lower()


def analyze_record(record: dict) -> dict:
    record_id = str(record["id"])
    raw_prediction = record["prediction"]

    parsed, parsing_status = parse_prediction(raw_prediction)

    failures = []
    evidence = []

    if parsing_status == "invalid":
        failures.append("invalid_json")
        evidence.append({
            "code": "invalid_json",
            "detail": "Prediction could not be parsed as a JSON object."
        })

    elif parsing_status == "recovered":
        failures.append("non_strict_json")
        evidence.append({
            "code": "non_strict_json",
            "detail": "A JSON object was recovered from surrounding text."
        })

    schema_valid = False
    predicted_response = ""

    if isinstance(parsed, dict):
        schema_valid, schema_errors = validate_prediction_schema(parsed)

        if not schema_valid:
            failures.append("schema_violation")
            evidence.append({
                "code": "schema_violation",
                "detail": schema_errors
            })

        predicted_category = parsed.get("category")
        predicted_intent = parsed.get("intent")

        if isinstance(predicted_category, str) and predicted_category.strip():
            if normalize(predicted_category) != normalize(record["expected_category"]):
                failures.append("category_mismatch")
                evidence.append({
                    "code": "category_mismatch",
                    "expected": record["expected_category"],
                    "predicted": predicted_category
                })

        if isinstance(predicted_intent, str) and predicted_intent.strip():
            if normalize(predicted_intent) != normalize(record["expected_intent"]):
                failures.append("intent_mismatch")
                evidence.append({
                    "code": "intent_mismatch",
                    "expected": record["expected_intent"],
                    "predicted": predicted_intent
                })

        predicted_response = parsed.get("response")

        if not isinstance(predicted_response, str) or not predicted_response.strip():
            failures.append("empty_response")
            evidence.append({
                "code": "empty_response",
                "detail": "The response field is missing, invalid, or blank."
            })
            predicted_response = ""

    expected_placeholders = extract_placeholders(record["expected_response"])
    predicted_placeholders = extract_placeholders(predicted_response)

    missing_placeholders = sorted(
        expected_placeholders - predicted_placeholders
    )
    unexpected_placeholders = sorted(
        predicted_placeholders - expected_placeholders
    )

    if missing_placeholders:
        failures.append("placeholder_missing")
        evidence.append({
            "code": "placeholder_missing",
            "expected_but_missing": missing_placeholders
        })

    if unexpected_placeholders:
        failures.append("placeholder_unexpected")
        evidence.append({
            "code": "placeholder_unexpected",
            "unexpected": unexpected_placeholders
        })

    hard_failures = [
        code for code in failures if code in HARD_FAILURE_CODES
    ]
    warnings = [
        code for code in failures if code in WARNING_CODES
    ]

    if any(code in hard_failures for code in {"invalid_json", "schema_violation"}):
        severity = "high"
    elif hard_failures:
        severity = "medium"
    elif warnings:
        severity = "low"
    else:
        severity = "none"

    return {
        "record_id": record_id,
        "parsing_status": parsing_status,
        "schema_valid": schema_valid,
        "failure_count": len(failures),
        "failure_codes": failures,
        "hard_failure_codes": hard_failures,
        "warning_codes": warnings,
        "has_hard_failure": bool(hard_failures),
        "has_warning": bool(warnings),
        "severity": severity,
        "evidence": evidence
    }


def analyze_dataset(records: list[dict]) -> dict:
    if not records:
        raise ValueError("Cannot analyze an empty dataset.")

    findings = [analyze_record(record) for record in records]

    hard_failure_counts = Counter(
        code
        for finding in findings
        for code in finding["hard_failure_codes"]
    )

    warning_counts = Counter(
        code
        for finding in findings
        for code in finding["warning_codes"]
    )

    records_with_hard_failures = sum(
        finding["has_hard_failure"] for finding in findings
    )

    records_with_warnings = sum(
        finding["has_warning"] for finding in findings
    )

    records_clean = sum(
        not finding["has_hard_failure"] and not finding["has_warning"]
        for finding in findings
    )

    total = len(findings)

    return {
        "total_records": total,
    "records_with_failures": sum(
        finding["has_hard_failure"] or finding["has_warning"]
        for finding in findings
    ),
        "records_with_failures": sum(
            finding["has_hard_failure"] or finding["has_warning"]
            for finding in findings
        ),
        "records_without_failures": records_clean,
        "records_with_hard_failures": records_with_hard_failures,
        "records_with_warnings": records_with_warnings,
        "records_clean": records_clean,
        "hard_failure_rate_pct": round(
            100 * records_with_hard_failures / total, 2
        ),
        "warning_rate_pct": round(
            100 * records_with_warnings / total, 2
        ),
        "hard_failure_counts": dict(hard_failure_counts),
        "warning_counts": dict(warning_counts),
        "findings": findings
    }
