
import unittest

from evaluation.recommendations import generate_recommendations


class TestImprovementRecommendations(unittest.TestCase):

    def test_generates_placeholder_recommendation(self):
        report = {
            "hard_failure_counts": {
                "placeholder_missing": 577
            },
            "warning_counts": {}
        }

        result = generate_recommendations(report)

        self.assertEqual(result["total_recommendations"], 1)
        self.assertEqual(
            result["recommendations"][0]["trigger_code"],
            "placeholder_missing"
        )
        self.assertEqual(
            result["recommendations"][0]["affected_records"],
            577
        )

    def test_generates_warning_recommendation(self):
        report = {
            "hard_failure_counts": {},
            "warning_counts": {
                "placeholder_unexpected": 786
            }
        }

        result = generate_recommendations(report)

        self.assertEqual(result["total_recommendations"], 1)
        self.assertEqual(
            result["recommendations"][0]["priority"],
            "medium"
        )

    def test_sorts_by_priority(self):
        report = {
            "hard_failure_counts": {
                "placeholder_missing": 577,
                "invalid_json": 50,
                "intent_mismatch": 7
            },
            "warning_counts": {}
        }

        result = generate_recommendations(report)
        priorities = [
            item["priority"]
            for item in result["recommendations"]
        ]

        self.assertEqual(
            priorities,
            ["critical", "high", "high"]
        )

    def test_no_failures_returns_empty_recommendations(self):
        report = {
            "hard_failure_counts": {},
            "warning_counts": {}
        }

        result = generate_recommendations(report)

        self.assertEqual(result["total_recommendations"], 0)
        self.assertEqual(result["recommendations"], [])

    def test_rejects_invalid_report(self):
        with self.assertRaises(ValueError):
            generate_recommendations(None)


if __name__ == "__main__":
    unittest.main()
