
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baseline_predictions.jsonl"
FINETUNED = ROOT / "finetuned_model.jsonl"
OUTPUT = ROOT / "exp004_human_review.csv"

SAMPLE_SIZE = 50
SEED = 42


def load_records(path):
    records = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                example_id = str(record["id"])
                if example_id in records:
                    raise ValueError(f"Duplicate ID: {example_id}")
                records[example_id] = record
    return records


def extract_finetuned_response(raw):
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("response"), str):
            return obj["response"], "json_response"
    except (json.JSONDecodeError, TypeError):
        pass

    return "", "extraction_failed"


def extract_baseline_response(raw):
    match = re.search(
        r"(?im)^\s*Response\s*:\s*",
        str(raw)
    )
    if match:
        response = str(raw)[match.end():].strip()
        if response:
            return response, "response_section"

    return "", "extraction_failed"


def stratified_sample(records, size, seed):
    groups = defaultdict(list)

    for record in records.values():
        groups[str(record["expected_intent"])].append(record)

    if size < len(groups):
        raise ValueError(
            f"Sample size {size} is smaller than "
            f"the number of intents {len(groups)}"
        )

    rng = random.Random(seed)

    for group in groups.values():
        rng.shuffle(group)

    # One example from every intent first.
    selected = [group.pop() for group in groups.values()]

    # Fill remaining places proportionally to availability.
    remaining = [
        record
        for group in groups.values()
        for record in group
    ]
    rng.shuffle(remaining)
    selected.extend(remaining[:size - len(selected)])

    rng.shuffle(selected)
    return selected


def main():
    baseline = load_records(BASELINE)
    finetuned = load_records(FINETUNED)

    if set(baseline) != set(finetuned):
        raise ValueError("Baseline and fine-tuned IDs do not match.")

    for example_id in baseline:
        for field in (
            "instruction",
            "expected_intent",
            "expected_category",
            "expected_response",
        ):
            if baseline[example_id].get(field) != finetuned[example_id].get(field):
                raise ValueError(
                    f"Mismatch for ID {example_id}, field {field}"
                )

    # Retain only examples where both models generated extractable responses.
    eligible = {}

    extraction_failures = []

    for example_id, record in finetuned.items():
        baseline_response, baseline_status = extract_baseline_response(
            baseline[example_id]["prediction"]
        )

        finetuned_response, finetuned_status = extract_finetuned_response(
            record["prediction"]
        )

        if baseline_response and finetuned_response:
            eligible[example_id] = record
        else:
            extraction_failures.append({
                "id": example_id,
                "baseline_status": baseline_status,
                "finetuned_status": finetuned_status,
            })

    print("Total aligned examples:", len(finetuned))
    print("Eligible for semantic comparison:", len(eligible))
    print("Excluded due to missing responses:", len(extraction_failures))
    print(
        "Baseline extraction failures:",
        sum(x["baseline_status"] == "extraction_failed"
            for x in extraction_failures)
    )

    print(
        "Fine-tuned extraction failures:",
        sum(x["finetuned_status"] == "extraction_failed"
            for x in extraction_failures)
    )

    if len(eligible) < SAMPLE_SIZE:
        raise ValueError(
            f"Only {len(eligible)} eligible examples; "
            f"need {SAMPLE_SIZE}."
        )

    selected = stratified_sample(eligible, SAMPLE_SIZE, SEED)
    rng = random.Random(SEED + 1)

    rows = []

    for record in selected:
        example_id = str(record["id"])

        baseline_response, baseline_status = (
            extract_baseline_response(
                baseline[example_id]["prediction"]
            )
        )

        finetuned_response, finetuned_status = (
            extract_finetuned_response(
                finetuned[example_id]["prediction"]
            )
        )



        # Randomize which model appears as A or B.
        if rng.choice([True, False]):
            response_a = baseline_response
            response_b = finetuned_response
            assignment = "A=baseline;B=finetuned"
        else:
            response_a = finetuned_response
            response_b = baseline_response
            assignment = "A=finetuned;B=baseline"

        rows.append({
            "id": example_id,
            "category": record["expected_category"],
            "intent": record["expected_intent"],
            "instruction": record["instruction"],
            "reference_response": record["expected_response"],
            "response_a": response_a,
            "response_b": response_b,
            "baseline_extraction": baseline_status,
            "finetuned_extraction": finetuned_status,
            "rating_a_correctness": "",
            "rating_a_relevance": "",
            "rating_a_completeness": "",
            "rating_a_clarity": "",
            "rating_b_correctness": "",
            "rating_b_relevance": "",
            "rating_b_completeness": "",
            "rating_b_clarity": "",
            "preferred_response": "",
            "reviewer_notes": "",
            "_assignment": assignment,
        })

    # Keep the model mapping separately, not in the review CSV.
    mapping_path = ROOT / "exp004_review_key.json"
    mapping_path.write_text(
        json.dumps({
            row["id"]: row.pop("_assignment")
            for row in rows
        }, indent=2),
        encoding="utf-8"
    )

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("EXP-004 review sample created.")
    print("Examples:", len(rows))
    print("Intents represented:", len(set(r["intent"] for r in rows)))
    print("Review CSV:", OUTPUT)
    print("Blind-review key:", mapping_path)


if __name__ == "__main__":
    main()
