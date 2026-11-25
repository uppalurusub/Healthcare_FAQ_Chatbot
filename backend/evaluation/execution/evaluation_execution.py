import mlflow

from mlflow.genai.scorers import (
    Correctness,
    Guidelines
)

from evaluation.evaluators.evaluator import (
    predict_fn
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
            "The response must be clear, relevant, "
            "professionally written and factually accurate."
        ),
        model=JUDGE_MODEL
    )
]

evaluation_dataset1 = [

    {
        "inputs": {
            "question": (
                "What is clinical trial monitoring?"
            )
        },
        "expectations": {
            "expected_response": (
                "Clinical trial monitoring ensures "
                "participant safety, protocol compliance "
                "and data integrity."
            )
        }
    },

    {
        "inputs": {
            "question": "What is informed consent?"
        },
        "expectations": {
            "expected_response": (
                "Informed consent is a process through "
                "which participants voluntarily agree "
                "to participate in a clinical trial "
                "after receiving relevant information."
            )
        }
    }
]

for index, sample in enumerate(evaluation_dataset):

    print(f"Evaluating sample {index + 1}")

    result = mlflow.genai.evaluate(
        data=[sample],
        predict_fn=predict_fn,
        scorers=scorers
    )

    #print(result.metrics)
    print("\nEvaluation Metrics:")

    for metric_name, metric_value in result.metrics.items():

        print(
            f"{metric_name}: {metric_value}"
        )



if __name__ == "__main__":

    mlflow.set_experiment(
        "Healthcare_FAQ_GenAI_Evaluation"
    )

    results = mlflow.genai.evaluate(
        data=evaluation_dataset,
        predict_fn=predict_fn,
        scorers=scorers
    )

    print("\nEvaluation completed")

    print("\nEvaluation Metrics:")

    print(results.metrics)