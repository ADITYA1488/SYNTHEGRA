
import json
from typing import Any


def parse_prediction(raw: str) -> tuple[Any | None, str]:
    """
    Parse a model prediction.

    Returns:
        (parsed_value, status)

    Status:
        strict      Complete output is valid JSON.
        recovered   A JSON object was extracted from surrounding text.
        invalid     No valid JSON object could be extracted.
    """
    if not isinstance(raw, str):
        return None, "invalid"

    raw = raw.strip()

    if not raw:
        return None, "invalid"

    # First, attempt to parse the complete output.
    try:
        return json.loads(raw), "strict"
    except json.JSONDecodeError:
        pass

    # Recover a JSON object without relying on a greedy regex.
    decoder = json.JSONDecoder()

    for index, character in enumerate(raw):
        if character != "{":
            continue

        try:
            parsed, _ = decoder.raw_decode(raw[index:])

            if isinstance(parsed, dict):
                return parsed, "recovered"

        except json.JSONDecodeError:
            continue

    return None, "invalid"
