
import json
import re
from pathlib import Path

from evaluation.parsing import parse_prediction
from evaluation.schema import validate_prediction_schema

path = Path("baseline_predictions.jsonl")

old_recovered = 0
new_recovered = 0
different = []

with path.open(encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

for record in records:
    raw = str(record["prediction"]).strip()

    try:
        json.loads(raw)
        continue
    except json.JSONDecodeError:
        pass

    # Previous recovery implementation
    old_parsed = None
    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if match:
        try:
            old_parsed = json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # New recovery implementation
    new_parsed, status = parse_prediction(raw)

    if old_parsed is not None:
        old_recovered += 1

    if status == "recovered":
        new_recovered += 1

    old_valid = (
        validate_prediction_schema(old_parsed)[0]
        if old_parsed is not None else False
    )
    new_valid = (
        validate_prediction_schema(new_parsed)[0]
        if new_parsed is not None else False
    )

    if (
        (old_parsed is None) != (new_parsed is None)
        or old_valid != new_valid
    ):
        different.append({
            "id": record.get("id"),
            "old_recovered": old_parsed is not None,
            "new_recovered": new_parsed is not None,
            "old_schema_valid": old_valid,
            "new_schema_valid": new_valid,
            "raw_output": raw[:1200],
        })

print("Old recovered:", old_recovered)
print("New recovered:", new_recovered)
print("Different cases:", len(different))

for item in different:
    print("\n" + "=" * 70)
    print(json.dumps(item, indent=2, ensure_ascii=False))
