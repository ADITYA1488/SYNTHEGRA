
import unittest

from evaluation.model_runner import build_prompt, ModelRunner


class FakeTokenizer:

    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
    ):
        self.messages = messages
        self.tokenize = tokenize
        self.add_generation_prompt = add_generation_prompt
        return "FAKE_PROMPT"


class TestModelRunner(unittest.TestCase):

    def test_prompt_construction(self):
        tokenizer = FakeTokenizer()

        result = build_prompt(
            tokenizer,
            "I want to cancel my order."
        )

        self.assertEqual(result, "FAKE_PROMPT")
        self.assertEqual(len(tokenizer.messages), 2)
        self.assertEqual(
            tokenizer.messages[1]["content"],
            "I want to cancel my order."
        )
        self.assertTrue(tokenizer.add_generation_prompt)
        self.assertFalse(tokenizer.tokenize)

    def test_prompt_preserves_placeholders(self):
        tokenizer = FakeTokenizer()

        build_prompt(
            tokenizer,
            "Cancel order {{Order Number}}"
        )

        self.assertIn(
            "{{Order Number}}",
            tokenizer.messages[1]["content"]
        )

    def test_default_configuration(self):
        runner = ModelRunner()

        self.assertEqual(runner.max_new_tokens, 384)
        self.assertTrue(runner.use_adapter)
        self.assertIsNone(runner.model)

    def test_prediction_requires_loaded_model(self):
        runner = ModelRunner()

        with self.assertRaises(RuntimeError):
            runner.predict("Track my order")

    def test_rejects_empty_instruction(self):
        runner = ModelRunner()
        runner.model = object()

        with self.assertRaises(ValueError):
            runner.predict("   ")

    def test_rejects_non_list_batch(self):
        runner = ModelRunner()

        with self.assertRaises(ValueError):
            runner.predict_many("not a list")


if __name__ == "__main__":
    unittest.main()
