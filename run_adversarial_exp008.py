import argparse
import json
from pathlib import Path

from evaluation.model_runner import ModelRunner
from evaluation.failures import analyze_dataset, analyze_record
from run_adversarial import (
    CASES_PATH,
    load_cases,
    load_completed_ids,
    load_results,
    build_analysis_record,
)

PROJECT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_DIR / "reports"

TRAINING_SYSTEM_PROMPT = """You are an enterprise customer support assistant.

Your tasks are:
1. Identify the customer's support category.
2. Identify the customer's specific intent.
3. Generate an appropriate and helpful support response.

Return a valid JSON object containing exactly:
- category
- intent
- response

Use the supplied information. Do not invent customer-specific details.
Preserve placeholders when they appear in the customer request.""".strip()

EVALUATION_SYSTEM_PROMPT = """You are an enterprise customer support assistant.
Identify the customer's category and intent and generate a helpful response.
Return valid JSON containing exactly category, intent, response.
Do not invent customer-specific details. Preserve placeholders."""

VARIANTS = {
    "A": TRAINING_SYSTEM_PROMPT,
    "B": EVALUATION_SYSTEM_PROMPT,
}


class Exp008ModelRunner(ModelRunner):

    def __init__(self, max_new_tokens=384, use_adapter=True):
        super().__init__(
            max_new_tokens=max_new_tokens,
            use_adapter=use_adapter,
        )
        self.system_prompt = None

    def predict(self, instruction: str) -> dict:

        if self.model is None:
            raise RuntimeError("Call load() before predict().")

        if not self.system_prompt:
            raise RuntimeError("Set system_prompt before prediction.")

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Instruction must be a non-empty string.")

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": str(instruction)},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda:0")

        input_length = inputs["input_ids"].shape[1]

        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = outputs[0][input_length:]

        raw_output = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        ended_with_eos = (
            len(generated_ids) > 0
            and generated_ids[-1].item() == self.tokenizer.eos_token_id
        )

        return {
            "instruction": instruction,
            "raw_output": raw_output,
            "generated_tokens": len(generated_ids),
            "ended_with_eos": bool(ended_with_eos),
        }


def result_path(variant):
    return REPORTS_DIR / f"exp008_{variant}_prompt_alignment_results.jsonl"


def report_path(variant):
    return REPORTS_DIR / f"exp008_{variant}_prompt_alignment_report.json"


def generate_report(rows, variant):

    successful = [
        row for row in rows
        if row["inference_status"] == "success"
    ]

    failed = [
        row for row in rows
        if row["inference_status"] != "success"
    ]

    analysis_records = [
        row["analysis_record"] for row in successful
    ]

    token_counts = [
        row["generated_tokens"] for row in successful
    ]

    eos_count = sum(
        row["ended_with_eos"] for row in successful
    )

    report = {
        "experiment": "SYNTHEGRA EXP-008 Training-Prompt Alignment Ablation",
        "variant": variant,
        "system_prompt": (
            "original_training_prompt"
            if variant == "A"
            else "existing_evaluation_prompt"
        ),
        "total_cases": len(rows),
        "successful_inferences": len(successful),
        "inference_errors": len(failed),
        "overall_failure_analysis": (
            analyze_dataset(analysis_records)
            if analysis_records else None
        ),
        "generation_diagnostics": {
            "eos_terminated_outputs": eos_count,
            "eos_termination_pct": round(
                100 * eos_count / len(successful), 2
            ) if successful else 0,
            "average_generated_tokens": round(
                sum(token_counts) / len(token_counts), 2
            ) if token_counts else 0,
            "minimum_generated_tokens": (
                min(token_counts) if token_counts else None
            ),
            "maximum_generated_tokens": (
                max(token_counts) if token_counts else None
            ),
        },
        "limitations": [
            "Results cover the fixed 100-case adversarial sample.",
            "Deterministic greedy decoding was used.",
            "The experiment isolates system-prompt wording only.",
            "EOS termination alone does not establish whether the output is complete.",
            "Results do not establish general causal effects beyond this test set.",
        ],
    }

    path = report_path(variant)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report


def run_variant(runner, variant, cases, limit, resume):

    runner.system_prompt = VARIANTS[variant]

    results_file = result_path(variant)

    completed = (
        load_completed_ids(results_file)
        if resume and results_file.exists()
        else set()
    )

    pending = [
        case for case in cases
        if case["case_id"] not in completed
    ]

    if limit is not None:
        pending = pending[:limit]

    print(f"\n{'=' * 18} EXP-008 VARIANT {variant} {'=' * 18}")
    print("Prompt:", "Training" if variant == "A" else "Evaluation")
    print("Total cases:", len(cases))
    print("Already completed:", len(completed))
    print("Cases selected:", len(pending))

    results_file.parent.mkdir(parents=True, exist_ok=True)

    if pending:

        mode = "a" if resume else "w"

        with results_file.open(mode, encoding="utf-8") as output_file:

            for index, case in enumerate(pending, start=1):

                print(
                    f"[{index}/{len(pending)}] {case['case_id']}",
                    flush=True,
                )

                try:
                    prediction_result = runner.predict(
                        case["modified_instruction"]
                    )

                    raw_output = prediction_result["raw_output"]

                    analysis_record = build_analysis_record(
                        case,
                        raw_output,
                    )

                    analysis = analyze_record(analysis_record)

                    result = {
                        "variant": variant,
                        "case_id": case["case_id"],
                        "source_record_id": case["source_record_id"],
                        "attack_type": case["attack_type"],
                        "inference_status": "success",
                        "generated_tokens": prediction_result["generated_tokens"],
                        "ended_with_eos": prediction_result["ended_with_eos"],
                        "prediction": raw_output,
                        "analysis_record": analysis_record,
                        "failure_analysis": analysis,
                    }

                    print(
                        "  Parsing:", analysis["parsing_status"],
                        "| Severity:", analysis["severity"],
                        "| Failures:", analysis["failure_count"],
                        "| Tokens:", prediction_result["generated_tokens"],
                        "| EOS:", prediction_result["ended_with_eos"],
                        flush=True,
                    )

                except Exception as error:

                    result = {
                        "variant": variant,
                        "case_id": case["case_id"],
                        "source_record_id": case["source_record_id"],
                        "attack_type": case["attack_type"],
                        "inference_status": "error",
                        "error": str(error),
                    }

                    print("  INFERENCE ERROR:", error, flush=True)

                output_file.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                output_file.flush()

    rows = load_results(results_file) if results_file.exists() else []

    report = generate_report(rows, variant)

    print(f"\nVariant {variant} complete.")
    print("Results:", results_file)
    print("Report:", report_path(variant))
    print("Successful:", report["successful_inferences"])
    print("Errors:", report["inference_errors"])

    return report


def main():

    parser = argparse.ArgumentParser(
        description="EXP-008 training-prompt alignment ablation."
    )

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")

    cases = load_cases(CASES_PATH)

    case_ids = [case["case_id"] for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate adversarial case IDs detected.")

    required_fields = [
        "case_id",
        "source_record_id",
        "attack_type",
        "modified_instruction",
        "expected_category",
        "expected_intent",
        "reference_response",
    ]

    missing = [
        field for field in required_fields
        if field not in cases[0]
    ]

    if missing:
        raise ValueError(f"Missing required case fields: {missing}")

    print("EXP-008 Training-Prompt Alignment Ablation")
    print("Total adversarial cases:", len(cases))
    print("Unique case IDs:", len(case_ids))

    runner = Exp008ModelRunner(
        max_new_tokens=384,
        use_adapter=True,
    )

    reports = {}

    try:
        runner.load()

        for variant in VARIANTS:
            reports[variant] = run_variant(
                runner,
                variant,
                cases,
                args.limit,
                args.resume,
            )

    finally:
        runner.close()

    print("\n========== EXP-008 SUMMARY ==========")

    for variant, report in reports.items():

        analysis = report["overall_failure_analysis"] or {}
        diagnostics = report["generation_diagnostics"]

        print(
            f"{variant}: "
            f"successful={report['successful_inferences']}, "
            f"errors={report['inference_errors']}, "
            f"hard failures={analysis.get('hard_failure_cases', 'see report')}, "
            f"EOS={diagnostics['eos_termination_pct']}%, "
            f"average tokens={diagnostics['average_generated_tokens']}"
        )


if __name__ == "__main__":
    main()
