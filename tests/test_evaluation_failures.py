
import unittest

from evaluation.failures import analyze_record, analyze_dataset


class TestFailureIntelligence(unittest.TestCase):

    def make_record(self, prediction):
        return {
            "id": 1,
            "expected_category": "ORDER",
            "expected_intent": "cancel_order",
            "expected_response": (
                "Your order {{Order Number}} has been cancelled."
            ),
            "prediction": prediction
        }

    def test_invalid_json_detected(self):
        result = analyze_record(self.make_record("This is not JSON"))

        self.assertIn("invalid_json", result["failure_codes"])
        self.assertIn("placeholder_missing", result["failure_codes"])

    def test_category_and_intent_mismatch(self):
        prediction = (
            '{"category":"PAYMENT",'
            '"intent":"refund_order",'
            '"response":"Your order {{Order Number}} has been cancelled."}'
        )

        result = analyze_record(self.make_record(prediction))

        self.assertIn("category_mismatch", result["failure_codes"])
        self.assertIn("intent_mismatch", result["failure_codes"])

    def test_placeholder_missing(self):
        prediction = (
            '{"category":"ORDER",'
            '"intent":"cancel_order",'
            '"response":"Your order has been cancelled."}'
        )

        result = analyze_record(self.make_record(prediction))

        self.assertIn("placeholder_missing", result["failure_codes"])

    def test_valid_record(self):
        prediction = (
            '{"category":"ORDER",'
            '"intent":"cancel_order",'
            '"response":"Your order {{Order Number}} has been cancelled."}'
        )

        result = analyze_record(self.make_record(prediction))

        self.assertEqual(result["failure_codes"], [])
        self.assertEqual(result["severity"], "none")

    def test_dataset_summary(self):
        records = [
            self.make_record("Invalid"),
            self.make_record(
                '{"category":"ORDER","intent":"cancel_order",'
                '"response":"Your order {{Order Number}} has been cancelled."}'
            )
        ]

        result = analyze_dataset(records)

        self.assertEqual(result["total_records"], 2)
        self.assertEqual(result["records_with_failures"], 1)
        self.assertEqual(result["records_without_failures"], 1)


if __name__ == "__main__":
    unittest.main()
