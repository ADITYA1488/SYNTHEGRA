from evaluation.exp007_model_runner import Exp007ModelRunner
from evaluation.adversarial import load_source_records
import json
from pathlib import Path

cases_path = Path("reports/adversarial_test_cases.json")

with cases_path.open("r", encoding="utf-8") as f:
    cases = json.load(f)

case = next(
    c for c in cases
    if c["case_id"] == "ADV-00103-INSTRUCTION_CONFLICT"
)

variants = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}

runner = Exp007ModelRunner(
    max_new_tokens=384,
    use_adapter=True,
)

try:
    runner.load()

    for name, (security, json_input) in variants.items():
        runner.use_security_rule = security
        runner.use_json_input = json_input

        result = runner.predict(case["modified_instruction"])

        # Reconstruct generated token IDs for an exact EOS check
        prompt = __import__(
            "evaluation.exp007_model_runner",
            fromlist=["build_exp007_prompt"]
        ).build_exp007_prompt(
            runner.tokenizer,
            case["modified_instruction"],
            use_security_rule=security,
            use_json_input=json_input,
        )

        inputs = runner.tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda:0")

        input_length = inputs["input_ids"].shape[1]

        with runner.torch.inference_mode():
            outputs = runner.model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=runner.tokenizer.pad_token_id,
                eos_token_id=runner.tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = outputs[0][input_length:].tolist()

        print("\n" + "=" * 65)
        print("VARIANT:", name)
        print("Generated tokens:", len(generated_ids))
        print("Last token ID:", generated_ids[-1] if generated_ids else None)
        print("EOS ID:", runner.tokenizer.eos_token_id)
        print("Ended with EOS:", bool(generated_ids) and generated_ids[-1] == runner.tokenizer.eos_token_id)
        print("Raw output:", runner.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ))

finally:
    runner.close()
