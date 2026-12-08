
import unittest

from evaluation.schema import validate_prediction_schema


class TestPredictionSchema(unittest.TestCase):

    def test_valid_schema(self):
        parsed = {
            "category": "Billing",
            "intent": "Refund",
            "response": "Your refund is being processed."
        }

        valid, errors = validate_prediction_schema(parsed)

        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_missing_field(self):
        parsed = {
            "category": "Billing",
            "intent": "Refund"
        }

        valid, errors = validate_prediction_schema(parsed)

        self.assertFalse(valid)
        self.assertTrue(any("Missing" in error for error in errors))

    def test_extra_field(self):
        parsed = {
            "category": "Billing",
            "intent": "Refund",
            "response": "Hello",
            "confidence": 0.9
        }

        valid, errors = validate_prediction_schema(parsed)

        self.assertFalse(valid)
        self.assertTrue(any("Unexpected" in error for error in errors))

    def test_non_string_field(self):
        parsed = {
            "category": "Billing",
            "intent": "Refund",
            "response": 123
        }

        valid, errors = validate_prediction_schema(parsed)

        self.assertFalse(valid)
        self.assertTrue(any("must be a string" in error for error in errors))

    def test_empty_field(self):
        parsed = {
            "category": "Billing",
            "intent": "Refund",
            "response": " "
        }

        valid, errors = validate_prediction_schema(parsed)

        self.assertFalse(valid)
        self.assertTrue(any("cannot be empty" in error for error in errors))

    def test_non_object(self):
        valid, errors = validate_prediction_schema(["Billing", "Refund"])

        self.assertFalse(valid)
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
