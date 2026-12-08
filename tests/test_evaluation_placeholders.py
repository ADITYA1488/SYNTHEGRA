
import unittest

from evaluation.placeholders import (
    extract_placeholders,
    evaluate_placeholder_preservation,
)


class TestPlaceholderEvaluation(unittest.TestCase):

    def test_extract_multiple_placeholder_formats(self):
        text = "Hello {{Name}}, order {Order ID}, [Email]"
        result = extract_placeholders(text)

        self.assertEqual(
            result,
            {"{{Name}}", "{Order ID}", "[Email]"},
        )

    def test_all_placeholders_preserved(self):
        result = evaluate_placeholder_preservation(
            ["Hello {{Name}}"],
            ["Hello {{Name}}"],
        )

        self.assertEqual(result["placeholder_preserved"], 1)
        self.assertEqual(result["example_level_preservation_pct"], 100.0)

    def test_missing_placeholder(self):
        result = evaluate_placeholder_preservation(
            ["Hello {{Name}}"],
            ["Hello customer"],
        )

        self.assertEqual(result["placeholder_preserved"], 0)
        self.assertEqual(result["examples_with_missing_placeholders"], 1)

    def test_partial_preservation(self):
        result = evaluate_placeholder_preservation(
            ["{{Name}} {{Order ID}}"],
            ["{{Name}}"],
        )

        self.assertEqual(result["placeholder_preserved"], 1)
        self.assertEqual(result["examples_partially_preserved"], 1)

    def test_no_expected_placeholders(self):
        result = evaluate_placeholder_preservation(
            ["Hello customer"],
            ["Hello customer"],
        )

        self.assertEqual(result["placeholder_total"], 0)
        self.assertEqual(result["example_level_preservation_pct"], 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_placeholder_preservation(
                ["{{Name}}"],
                [],
            )


if __name__ == "__main__":
    unittest.main()
