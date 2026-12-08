
import unittest

from evaluation.metrics import evaluate_records


class TestEvaluationMetrics(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "prediction": (
                    '{"category":"Billing","intent":"Refund",'
                    '"response":"Your refund is being processed."}'
                ),
                "expected_category": "Billing",
                "expected_intent": "Refund",
                "expected_response": "Your refund is being processed."
            },
            {
                "prediction": (
                    'Result: {"category":"Account","intent":"Login",'
                    '"response":"Try resetting your password."}'
                ),
                "expected_category": "Account",
                "expected_intent": "Login",
                "expected_response": "Try resetting your password."
            },
            {
                "prediction": "not valid JSON",
                "expected_category": "Billing",
                "expected_intent": "Payment",
                "expected_response": "Please check your payment."
            },
        ]

    def test_parsing_counts(self):
        result = evaluate_records(self.records)

        self.assertEqual(result["parsing"]["strict_json_count"], 1)
        self.assertEqual(result["parsing"]["recovered_json_count"], 1)
        self.assertEqual(result["parsing"]["invalid_count"], 1)

    def test_schema_counts(self):
        result = evaluate_records(self.records)

        self.assertEqual(
            result["schema"]["strict_schema_valid_count"], 1
        )
        self.assertEqual(
            result["schema"]["recovered_schema_valid_count"], 1
        )
        self.assertEqual(
            result["schema"]["total_schema_valid_count"], 2
        )

    def test_classification_counts(self):
        result = evaluate_records(self.records)

        classification = result["classification"]

        self.assertEqual(classification["category_correct"], 2)
        self.assertEqual(classification["category_evaluable"], 2)
        self.assertEqual(classification["intent_correct"], 2)
        self.assertEqual(classification["intent_evaluable"], 2)

    def test_empty_dataset(self):
        with self.assertRaises(ValueError):
            evaluate_records([])


if __name__ == "__main__":
    unittest.main()
