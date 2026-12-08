
from evaluation.model_runner import ModelRunner
from evaluation.parsing import parse_prediction
from evaluation.schema import validate_prediction_schema


def main():
    runner = ModelRunner(max_new_tokens=384)

    try:
        runner.load()

        result = runner.predict(
            "I want to cancel my order {{Order Number}}"
        )

        raw_output = result["raw_output"]
        parsed, parsing_status = parse_prediction(raw_output)

        schema_valid, schema_errors = validate_prediction_schema(parsed)

        print("\n===== INFERENCE RESULT =====")
        print("Instruction:", result["instruction"])
        print("Generated tokens:", result["generated_tokens"])
        print("Raw output:", raw_output)
        print("Parsing status:", parsing_status)
        print("Schema valid:", schema_valid)
        print("Schema errors:", schema_errors)

    finally:
        runner.close()


if __name__ == "__main__":
    main()
