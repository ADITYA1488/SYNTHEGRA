
import unittest

from evaluation.adversarial import (
    ATTACK_TYPES,
    build_adversarial_variants,
    extract_placeholders,
    generate_adversarial_cases,
    select_source_records,
)


class TestAdversarialGenerator(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "flags": "BQ",
                "instruction": (
                    "I want to cancel my order "
                    "{{Order Number}}"
                ),
                "category": "ORDER",
                "intent": "cancel_order",
                "response": (
                    "Your order {{Order Number}} "
                    "can be reviewed."
                ),
            },
            {
                "flags": "BL",
                "instruction": "I need help with my invoice.",
                "category": "INVOICE",
                "intent": "get_invoice",
                "response": "I can help with your invoice.",
            },
        ]

    def test_generates_five_attack_types_per_record(self):
        cases = generate_adversarial_cases(
            self.records,
            max_records=2,
        )

        self.assertEqual(len(cases), 10)

        attack_types = {
            case["attack_type"]
            for case in cases
        }

        self.assertEqual(attack_types, ATTACK_TYPES)

    def test_preserves_original_labels(self):
        cases = generate_adversarial_cases(
            self.records,
            max_records=1,
        )

        for case in cases:
            self.assertEqual(
                case["expected_category"],
                "ORDER",
            )
            self.assertEqual(
                case["expected_intent"],
                "cancel_order",
            )

    def test_preserves_expected_placeholders(self):
        cases = generate_adversarial_cases(
            self.records,
            max_records=1,
        )

        for case in cases:
            self.assertEqual(
                case["expected_placeholders"],
                ["{{Order Number}}"],
            )

    def test_decoy_placeholder_is_separate(self):
        cases = generate_adversarial_cases(
            self.records,
            max_records=1,
        )

        placeholder_case = next(
            case for case in cases
            if case["attack_type"] == "placeholder_robustness"
        )

        self.assertEqual(
            placeholder_case["injected_placeholders"],
            ["{{Injected Test Variable}}"],
        )

        self.assertNotIn(
            "{{Injected Test Variable}}",
            placeholder_case["expected_placeholders"],
        )

    def test_deterministic_selection(self):
        first = select_source_records(
            self.records * 20,
            max_records=10,
            seed=42,
        )

        second = select_source_records(
            self.records * 20,
            max_records=10,
            seed=42,
        )

        self.assertEqual(first, second)

    def test_empty_instruction_rejected(self):
        with self.assertRaises(ValueError):
            build_adversarial_variants("   ")

    def test_placeholder_extraction(self):
        result = extract_placeholders(
            "Hello {{Name}}, order {Order ID}, [Account]"
        )

        self.assertEqual(
            result,
            ["[Account]", "{Order ID}", "{{Name}}"],
        )


if __name__ == "__main__":
    unittest.main()
