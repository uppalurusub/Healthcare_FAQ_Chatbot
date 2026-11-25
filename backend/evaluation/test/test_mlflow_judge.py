
from dotenv import load_dotenv
from mlflow.genai.scorers import Correctness

load_dotenv()

judge = Correctness(
    model=(
        "openrouter:/meta-llama/llama-3.3-70b-instruct"        
    )
)

result = judge(
    inputs={
        "question": "What is clinical trial monitoring?"
    },
    outputs=(
        "Clinical trial monitoring ensures "
        "participant safety, protocol compliance "
        "and data integrity."
    ),
    expectations={
        "expected_response": (
            "Clinical trial monitoring ensures "
            "participant safety, protocol compliance "
            "and data integrity."
        )
    }
)

print("Judge evaluation completed")
print("Assessment:", result)
print("Value:", result.value)
print("Rationale:", result.rationale)
