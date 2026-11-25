from mlflow.genai.scorers import (
    Correctness,
    Guidelines
)
from evaluation.datasets.healthcare_faq_dataset import evaluation_dataset
JUDGE_MODEL = (
    "openrouter:/meta-llama/llama-3.3-70b-instruct"
)

scorers = [

    Correctness(
        model=JUDGE_MODEL
    ),

    Guidelines(
        name="professional_response",
        guidelines=(
            "The answer must be professionally written, "
            "clear, accurate and relevant."
        ),
        model=JUDGE_MODEL
    ),

    Guidelines(
        name="no_unsupported_claims",
        guidelines=(
            "The answer must not present unsupported "
            "information as established fact."
        ),
        model=JUDGE_MODEL
    )
]