
"""
Module: evaluation/execution/evaluation_execution.py

Purpose:
    Execute Healthcare FAQ GenAI evaluation,
    collect prediction costs and log them to MLflow.
"""

import mlflow
import os
from app.config.settings import settings
logger = settings.get_logger()

from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
)

from evaluation.evaluators.evaluator import (
    predict_fn,
    reset_prediction_costs,
    get_prediction_costs,
)

from evaluation.datasets.healthcare_faq_dataset import (
    evaluation_dataset,
)

from evaluation.metrics.cost_metrics import (
    CostMetrics,
    log_cost_metrics,
)


JUDGE_MODEL = (
    "openrouter:/meta-llama/llama-3.3-70b-instruct"
)


def build_scorers():

    return [

        Correctness(
            model=JUDGE_MODEL,
            timeout=180,
            inference_params={
                "temperature": 0.0,
                "max_tokens": 512,
            },
        ),

        Guidelines(
            name="professional_response",
            guidelines=(
                "The response must be clear, relevant, "
                "professionally written and factually accurate. "
                "It must use professional language and must not "
                "invent medical information."
            ),
            model=JUDGE_MODEL,
            timeout=180,
            inference_params={
                "temperature": 0.0,
                "max_tokens": 512,
            },
        ),
    ]






def aggregate_prediction_costs():

    records = get_prediction_costs()

    if not records:
        logger.warning(
            "No prediction cost records collected"
        )
        return None

    total_input_tokens = sum(
        item.input_tokens for item in records
    )

    total_output_tokens = sum(
        item.output_tokens for item in records
    )

    total_tokens = sum(
        item.total_tokens for item in records
    )

    total_input_cost = sum(
        item.input_cost_usd for item in records
    )

    total_output_cost = sum(
        item.output_cost_usd for item in records
    )

    total_cost = sum(
        item.total_cost_usd for item in records
    )

    total_execution_time = sum(
        item.execution_time_seconds for item in records
    )

    sources = {
        item.cost_source for item in records
    }

    cost_source = (
        sources.pop()
        if len(sources) == 1
        else "mixed"
    )

    return CostMetrics(
        model_name=records[0].model_name,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        total_tokens=total_tokens,
        input_cost_usd=total_input_cost,
        output_cost_usd=total_output_cost,
        total_cost_usd=total_cost,
        llm_call_count=len(records),
        execution_time_seconds=total_execution_time,
        cost_source=cost_source,
        provider_request_id=None,
    )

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

def validate_evaluation_dataset(dataset):

    if not dataset:
        raise ValueError(
            "Evaluation dataset is empty"
        )

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index + 1} must be a dictionary"
            )

        inputs = sample.get("inputs")
        expectations = sample.get("expectations")

        if not isinstance(inputs, dict):
            raise ValueError(
                f"Sample {index + 1}: inputs must be a dictionary"
            )

        if not inputs.get("question"):
            raise ValueError(
                f"Sample {index + 1}: question is missing"
            )

        if not isinstance(expectations, dict):
            raise ValueError(
                f"Sample {index + 1}: expectations are missing"
            )

        if not expectations.get("expected_response"):
            raise ValueError(
                f"Sample {index + 1}: expected_response is missing"
            )

    logger.success(
        "Evaluation dataset validation passed | samples={}",
        len(dataset),
    )

def run_evaluation():

    mlflow.set_experiment(
        "Healthcare_FAQ_GenAI_Evaluation"
    )

    scorers = build_scorers()

    reset_prediction_costs()

    logger.info(
        "Starting Healthcare FAQ GenAI evaluation | "
        "samples={}",
        len(evaluation_dataset),
    )

    

    try:
        logger.info(
            "Evaluation dataset type: {}",
            type(evaluation_dataset).__name__,
        )

        logger.info(
            "Evaluation dataset length: {}",
            len(evaluation_dataset),
        )

        for index, sample in enumerate(evaluation_dataset):

            logger.info(
                "Dataset sample {} | keys={}",
                index + 1,
                list(sample.keys()),
            )

            logger.info(
                "Dataset sample {} | input_keys={}",
                index + 1,
                list(sample.get("inputs", {}).keys()),
            )

            logger.info(
                "Dataset sample {} | expectation_keys={}",
                index + 1,
                list(sample.get("expectations", {}).keys()),
            )

        validate_evaluation_dataset(evaluation_dataset)

        result = mlflow.genai.evaluate(
            data=evaluation_dataset,
            predict_fn=predict_fn,
            scorers=scorers,
        )

        logger.success(
            "GenAI evaluation completed | run_id={}",
            result.run_id,
        )

        logger.info(
            "Evaluation result type: {}",
            type(result).__name__,
        )

        logger.info(
            "Evaluation result metrics: {}",
            result.metrics,
        )

        if hasattr(result, "tables"):
            logger.info(
                "Evaluation result tables: {}",
                list(result.tables.keys()),
            )

        # Log aggregate prediction costs to the evaluation run.
        aggregated_cost = aggregate_prediction_costs()

        if aggregated_cost is not None:

            log_cost_metrics(
                metrics=aggregated_cost,
                run_id=result.run_id,
                step=0,
            )

            logger.success(
                "Evaluation prediction costs logged | "
                "run_id={} | calls={} | tokens={} | "
                "cost_usd={:.15f}",
                result.run_id,
                aggregated_cost.llm_call_count,
                aggregated_cost.total_tokens,
                aggregated_cost.total_cost_usd,
            )

        logger.info("Evaluation metrics:")

        for metric_name, metric_value in result.metrics.items():

            logger.info(
                "{}: {}",
                metric_name,
                metric_value,
            )

        return result

    except Exception:
        logger.exception(
            "Healthcare FAQ GenAI evaluation failed"
        )
        raise

test_dataset = [
    {
        "inputs": {
            "question": "What is clinical trial monitoring?"
        },

        "outputs": (
            "Clinical trial monitoring ensures "
            "participant safety, protocol compliance "
            "and data integrity."
        ),

        "expectations": {
            "expected_response": (
                "Clinical trial monitoring ensures "
                "participant safety, protocol compliance "
                "and data integrity."
            )
        },
    }
]

def test_correctness():

    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError(
            "OPENROUTER_API_KEY is not configured"
        )

    mlflow.set_experiment(
        "Healthcare_FAQ_Correctness_Test"
    )

    scorer = Correctness(
        model=JUDGE_MODEL,
        timeout=180,
        inference_params={
            "temperature": 0.0,
            "max_tokens": 512,
        },
    )

    logger.info(
        "Starting isolated Correctness evaluation | "
        "judge_model={}",
        JUDGE_MODEL,
    )

    logger.info(
        "Correctness test dataset size: {}",
        len(test_dataset),
    )

    result = mlflow.genai.evaluate(
        data=evaluation_dataset,
        predict_fn=None,
        scorers=[scorer],
    )

    logger.success(
        "Correctness evaluation completed | run_id={}",
        result.run_id,
    )

    logger.info(
        "Correctness metrics: {}",
        result.metrics,
    )

    return result




if __name__ == "__main__":

    mlflow.autolog(disable=True)
    #MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION

    print("===============================")
    print("Run Evaluation: ")
    run_evaluation()
    print("===============================")

    print("===============================")
    print("Test Correctness: ")
    test_correctness()
    print("===============================")