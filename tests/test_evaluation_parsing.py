
import unittest

from evaluation.parsing import parse_prediction


class TestPredictionParsing(unittest.TestCase):

    def test_strict_json(self):
        raw = '{"category":"Billing","intent":"Refund","response":"Hello"}'

        parsed, status = parse_prediction(raw)

        self.assertEqual(status, "strict")
        self.assertEqual(parsed["category"], "Billing")

    def test_json_with_surrounding_text(self):
        raw = (
            'Here is the result:\n'
            '{"category":"Billing","intent":"Refund","response":"Hello"}'
        )

        parsed, status = parse_prediction(raw)

        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["intent"], "Refund")

    def test_malformed_json(self):
        raw = '{"category":"Billing","intent":'

        parsed, status = parse_prediction(raw)

        self.assertIsNone(parsed)
        self.assertEqual(status, "invalid")

    def test_empty_output(self):
        parsed, status = parse_prediction("")

        self.assertIsNone(parsed)
        self.assertEqual(status, "invalid")

    def test_valid_json_but_not_object(self):
        parsed, status = parse_prediction('["Billing", "Refund"]')

        self.assertEqual(status, "strict")
        self.assertIsInstance(parsed, list)

    def test_braces_inside_json_string(self):
        raw = '{"category":"Billing","intent":"Refund","response":"Use {code}"}'

        parsed, status = parse_prediction(raw)

        self.assertEqual(status, "strict")
        self.assertEqual(parsed["response"], "Use {code}")



    def test_customer_message_with_order_placeholder(self):
        raw = (
            'Customer: "Cancel order {{Order Number}}"\n\n'
            'Response: {"category":"Customer Service",'
            '"intent":"Request for Order Cancellation",'
            '"response":"Please provide your order number."}'
        )
        parsed, status = parse_prediction(raw)
        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["category"], "Customer Service")

    def test_customer_message_with_account_placeholder(self):
        raw = (
            'Customer: "Cancel {{Account Category}}"\n\n'
            'Response: {"category":"Customer Support",'
            '"intent":"Request for Account Cancellation",'
            '"response":"Please provide your account number."}'
        )
        parsed, status = parse_prediction(raw)
        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["category"], "Customer Support")

    def test_customer_message_with_person_placeholder(self):
        raw = (
            'Customer: "Get bill from {{Person Name}}"\n\n'
            'Response: {"category":"Billing","intent":"Request Bill",'
            '"response":"Contact {{Person Name}} directly."}'
        )
        parsed, status = parse_prediction(raw)
        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["category"], "Billing")

    def test_customer_message_with_profile_placeholder(self):
        raw = (
            'Customer: "Use {{Account Category}} profile?"\n\n'
            'Response: {"category":"User Support",'
            '"intent":"Request for Profile Access",'
            '"response":"Please provide your credentials."}'
        )
        parsed, status = parse_prediction(raw)
        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["category"], "User Support")

    def test_explanatory_text_before_json_response(self):
        raw = (
            'Customer: Find purchase order {{Order Number}}.\n'
            'Response Format:\n'
            '{"category":"Customer Support",'
            '"intent":"Find Purchase Order",'
            '"response":"Please provide more details."}'
        )
        parsed, status = parse_prediction(raw)
        self.assertEqual(status, "recovered")
        self.assertEqual(parsed["category"], "Customer Support")



if __name__ == "__main__":
    unittest.main()
