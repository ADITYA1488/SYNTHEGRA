
import gc
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = PROJECT_DIR / "adapter"

SYSTEM_PROMPT = """You are an enterprise customer support assistant.
Identify the customer's category and intent and generate a helpful response.
Return valid JSON containing exactly category, intent, response.
Do not invent customer-specific details. Preserve placeholders."""


def build_prompt(tokenizer: Any, instruction: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(instruction)},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


class ModelRunner:

    def __init__(
        self,
        max_new_tokens: int = 384,
        use_adapter: bool = True,
    ):
        self.max_new_tokens = max_new_tokens
        self.use_adapter = use_adapter

        self.tokenizer = None
        self.model = None
        self.torch = None

    def load(self) -> None:
        if self.model is not None:
            return

        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
        )
        from peft import PeftModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available.")

        self.torch = torch

        print("Loading local tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            ADAPTER_DIR,
            local_files_only=True,
        )

        print("Loading base model...")

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

        if self.use_adapter:
            print("Loading LoRA adapter...")

            model = PeftModel.from_pretrained(
                model,
                ADAPTER_DIR,
                is_trainable=False,
                local_files_only=True,
            )

        model.eval()
        self.model = model

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = (
                self.tokenizer.eos_token_id
            )

        print("Model loaded successfully.")
        print("GPU:", torch.cuda.get_device_name(0))

    def predict(self, instruction: str) -> dict:
        if self.model is None:
            raise RuntimeError("Call load() before predict().")

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Instruction must be a non-empty string.")

        prompt = build_prompt(self.tokenizer, instruction)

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

        generated_tokens = outputs[0][input_length:]

        raw_output = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        return {
            "instruction": instruction,
            "raw_output": raw_output,
            "generated_tokens": len(generated_tokens),
        }

    def predict_many(self, instructions: list[str]) -> list[dict]:
        if not isinstance(instructions, list):
            raise ValueError("instructions must be a list.")

        # Sequential generation limits GPU memory usage.
        return [
            self.predict(instruction)
            for instruction in instructions
        ]

    def close(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if self.torch is not None:
            gc.collect()

            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

        print("Model resources released.")
