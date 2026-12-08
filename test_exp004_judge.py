import csv
import json
import subprocess

with open("exp004_human_review.csv", encoding="utf-8-sig") as f:
    row = next(csv.DictReader(f))

prompt = f"""
/no_think

You are an impartial evaluator of customer-support responses.

Evaluate Response A and Response B against the customer instruction.

CUSTOMER INSTRUCTION:
{row['instruction']}

REFERENCE RESPONSE:
{row['reference_response']}

RESPONSE A:
{row['response_a']}

RESPONSE B:
{row['response_b']}

Score each response independently on:
- correctness
- relevance
- completeness
- clarity

Use integer scores from 1 to 5.

Do not reward matching the reference wording.
Penalize invented customer-specific details.
If information is insufficient, do not assume facts.

Return ONLY valid JSON in this schema:
{{
  "response_a": {{
    "correctness": 1,
    "relevance": 1,
    "completeness": 1,
    "clarity": 1,
    "reason": "..."
  }},
  "response_b": {{
    "correctness": 1,
    "relevance": 1,
    "completeness": 1,
    "clarity": 1,
    "reason": "..."
  }},
  "preferred_response": "A, B, or Tie"
}}
"""

result = subprocess.run(
    ["ollama", "run", "qwen3:4b"],
    input=prompt,
    capture_output=True,
    text=True,
    encoding="utf-8",
    timeout=300
)

print(result.stdout)
print("Return code:", result.returncode)