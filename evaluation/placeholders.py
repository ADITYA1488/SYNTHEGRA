
import re
from collections import Counter
from typing import Any

PLACEHOLDER_PATTERN = re.compile(
    r"\[[^\[\]]+\]|\{\{[^{}]+\}\}|\{[^{}]+\}"
)


def extract_placeholders(text: Any) -> set[str]:
    return set(PLACEHOLDER_PATTERN.findall(str(text)))


def evaluate_placeholder_preservation(
    expected_responses: list[str],
    predicted_responses: list[str | None],
) -> dict:
    if len(expected_responses) != len(predicted_responses):
        raise ValueError(
            "Expected and predicted response counts must match."
        )

    placeholder_total = 0
    placeholder_preserved = 0
    examples_with_placeholders = 0
    examples_fully_preserved = 0
    examples_partially_preserved = 0
    examples_with_missing_placeholders = 0

    for expected, predicted in zip(
        expected_responses, predicted_responses
    ):
        expected_tokens = extract_placeholders(expected)

        if not expected_tokens:
            continue

        examples_with_placeholders += 1

        predicted_tokens = extract_placeholders(
            predicted if predicted is not None else ""
        )

        preserved = expected_tokens & predicted_tokens
        missing = expected_tokens - predicted_tokens

        placeholder_total += len(expected_tokens)
        placeholder_preserved += len(preserved)

        if not missing:
            examples_fully_preserved += 1
        elif preserved:
            examples_partially_preserved += 1
            examples_with_missing_placeholders += 1
        else:
            examples_with_missing_placeholders += 1

    def percentage(numerator: int, denominator: int) -> float:
        return (
            round(100 * numerator / denominator, 2)
            if denominator else 0.0
        )

    return {
        "placeholder_total": placeholder_total,
        "placeholder_preserved": placeholder_preserved,
        "placeholder_preservation_pct": percentage(
            placeholder_preserved, placeholder_total
        ),
        "examples_with_placeholders": examples_with_placeholders,
        "examples_fully_preserved": examples_fully_preserved,
        "examples_partially_preserved": examples_partially_preserved,
        "examples_with_missing_placeholders":
            examples_with_missing_placeholders,
        "example_level_preservation_pct": percentage(
            examples_fully_preserved, examples_with_placeholders
        ),
    }
