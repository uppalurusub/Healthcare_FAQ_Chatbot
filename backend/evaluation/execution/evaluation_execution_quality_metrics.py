
"""
Module: evaluation_execution.py

Purpose:
    Execute Healthcare FAQ GenAI evaluation using
    MLflow 3.18.0 and Loguru.

Evaluation metrics:
    1. Completeness
    2. Correctness
    3. Equivalence
    4. Expectations Guidelines
    5. Fluency
    6. Relevance to Query
    7. Retrieval Groundedness
    8. Retrieval Relevance
    9. Retrieval Sufficiency
    10. Safety
    11. Summarization
    12. Tool Call Correctness
    13. Tool Call Efficiency

Framework:
    MLflow GenAI Evaluation
    OpenRouter
    Loguru
"""

import os
import time
from typing import Any

import mlflow

from app.config.settings import settings
logger = settings.get_logger()

from dotenv import load_dotenv
from evaluation.metrics.quality_metrics import assess_quality

from mlflow.genai.scorers import (
    Completeness,
    Correctness,
    Equivalence,
    ExpectationsGuidelines,
    Fluency,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    RetrievalSufficiency,
    Safety,
    Summarization,
    ToolCallCorrectness,
    ToolCallEfficiency,
)

from evaluation.evaluators.evaluator import predict_fn

from evaluation.datasets.healthcare_faq_dataset import (
    evaluation_dataset
)


# ---------------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------

load_dotenv()


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "Healthcare_FAQ_GenAI_Evaluation"
)

JUDGE_MODEL = os.getenv(
    "MLFLOW_GENAI_JUDGE_DEFAULT_MODEL",
    "openrouter:/meta-llama/llama-3.3-70b-instruct"
)

# Evaluation execution mode:
# all  = All 13 scorers
# faq  = FAQ-oriented scorers
# rag  = Retrieval-oriented scorers
# agent = Tool-call scorers
# summary = Summarization scorer

EVALUATION_MODE = os.getenv(
    "EVALUATION_MODE",
    "all"
).lower()

# Set to true only if your evaluation dataset
# contains the required trace and task information.

ENABLE_RETRIEVAL_METRICS = (
    os.getenv("ENABLE_RETRIEVAL_METRICS", "true").lower()
    == "true"
)

ENABLE_TOOL_METRICS = (
    os.getenv("ENABLE_TOOL_METRICS", "true").lower()
    == "true"
)

ENABLE_SUMMARIZATION_METRIC = (
    os.getenv("ENABLE_SUMMARIZATION_METRIC", "true").lower()
    == "true"
)


# ---------------------------------------------------------
# 3. LOGGING CONFIGURATION
# ---------------------------------------------------------

logger.info("=" * 70)
logger.info("HEALTHCARE FAQ - GENAI EVALUATION")
logger.info("=" * 70)


# ---------------------------------------------------------
# 4. BUILD EVALUATION SCORERS
# ---------------------------------------------------------

def build_scorers() -> list:

    logger.info(
        "Initializing MLflow evaluation scorers | judge_model={}",
        JUDGE_MODEL
    )

    # FAQ quality scorers
    faq_scorers = [

        Completeness(
            model=JUDGE_MODEL
        ),

        Correctness(
            model=JUDGE_MODEL
        ),

        Equivalence(
            model=JUDGE_MODEL
        ),

        ExpectationsGuidelines(
            model=JUDGE_MODEL
        ),

        Fluency(
            model=JUDGE_MODEL
        ),

        RelevanceToQuery(
            model=JUDGE_MODEL
        ),

        Safety(
            model=JUDGE_MODEL
        )
    ]

    # Retrieval / RAG scorers
    retrieval_scorers = []

    if ENABLE_RETRIEVAL_METRICS:

        retrieval_scorers = [

            RetrievalGroundedness(
                model=JUDGE_MODEL
            ),

            RetrievalRelevance(
                model=JUDGE_MODEL
            ),

            RetrievalSufficiency(
                model=JUDGE_MODEL
            )
        ]

    # Summarization scorer
    summarization_scorers = []

    if ENABLE_SUMMARIZATION_METRIC:

        summarization_scorers = [

            Summarization(
                model=JUDGE_MODEL
            )
        ]

    # Tool-call scorers
    tool_scorers = []

    if ENABLE_TOOL_METRICS:

        tool_scorers = [

            ToolCallCorrectness(
                model=JUDGE_MODEL
            ),

            ToolCallEfficiency(
                model=JUDGE_MODEL
            )
        ]

    # Select scorers based on evaluation mode
    if EVALUATION_MODE == "faq":

        scorers = faq_scorers

    elif EVALUATION_MODE == "rag":

        scorers = faq_scorers + retrieval_scorers

    elif EVALUATION_MODE == "agent":

        scorers = faq_scorers + tool_scorers

    elif EVALUATION_MODE == "summary":

        scorers = summarization_scorers

    elif EVALUATION_MODE == "all":

        scorers = (
            faq_scorers
            + retrieval_scorers
            + summarization_scorers
            + tool_scorers
        )

    else:

        raise ValueError(
            f"Unsupported evaluation mode: {EVALUATION_MODE}"
        )

    if not scorers:

        raise ValueError(
            "No evaluation scorers configured"
        )

    logger.success(
        "Evaluation scorers initialized | count={}",
        len(scorers)
    )

    for scorer in scorers:

        logger.info(
            "Registered scorer | name={}",
            scorer.name
        )

    return scorers


# ---------------------------------------------------------
# 5. CONFIGURE MLFLOW
# ---------------------------------------------------------

def configure_mlflow() -> None:

    try:

        logger.info(
            "Configuring MLflow tracking"
        )

        mlflow.set_tracking_uri(
            MLFLOW_TRACKING_URI
        )

        mlflow.set_experiment(
            MLFLOW_EXPERIMENT_NAME
        )

        logger.success(
            "MLflow configured | tracking_uri={} | experiment={}",
            MLFLOW_TRACKING_URI,
            MLFLOW_EXPERIMENT_NAME
        )

    except Exception:

        logger.exception(
            "MLflow configuration failed"
        )

        raise


# ---------------------------------------------------------
# 6. VALIDATE EVALUATION DATASET
# ---------------------------------------------------------

def validate_dataset(data: list[dict]) -> None:

    if not data:

        raise ValueError(
            "Evaluation dataset is empty"
        )

    for index, record in enumerate(data, start=1):

        if not isinstance(record, dict):

            raise TypeError(
                f"Dataset record {index} must be a dictionary"
            )

        inputs = record.get("inputs")

        if not isinstance(inputs, dict):

            raise ValueError(
                f"Dataset record {index} requires an inputs dictionary"
            )

        if "question" not in inputs:

            raise ValueError(
                f"Dataset record {index} is missing inputs.question"
            )

        expectations = record.get("expectations", {})

        if not isinstance(expectations, dict):

            raise ValueError(
                f"Dataset record {index} expectations must be a dictionary"
            )

    logger.success(
        "Evaluation dataset validated | records={}",
        len(data)
    )


# ---------------------------------------------------------
# 7. LOG EVALUATION METRICS
# ---------------------------------------------------------

def log_evaluation_metrics(results: Any) -> None:

    logger.info("-" * 70)
    logger.info("EVALUATION METRICS")
    logger.info("-" * 70)

    metrics = results.metrics

    for metric_name, metric_value in metrics.items():

        try:

            value = float(metric_value)

            logger.info(
                "Evaluation metric | {} = {:.4f}",
                metric_name,
                value
            )

        except (TypeError, ValueError):

            logger.info(
                "Evaluation metric | {} = {}",
                metric_name,
                metric_value
            )

    logger.success(
        "Aggregate evaluation metrics logged"
    )


# ---------------------------------------------------------
# 8. LOG SAMPLE-WISE RESULTS
# ---------------------------------------------------------

def log_sample_results(results: Any) -> None:

    logger.info("-" * 70)
    logger.info("SAMPLE-WISE EVALUATION RESULTS")
    logger.info("-" * 70)

    result_df = getattr(
        results,
        "result_df",
        None
    )

    if result_df is None:

        logger.warning(
            "Sample-wise result DataFrame is unavailable"
        )

        return

    logger.info(
        "Evaluation result rows={}",
        len(result_df)
    )

    # Log the complete result table to a CSV file
    reports_dir = "evaluation/reports"

    os.makedirs(
        reports_dir,
        exist_ok=True
    )

    report_path = os.path.join(
        reports_dir,
        "evaluation_results.csv"
    )

    result_df.to_csv(
        report_path,
        index=False
    )

    logger.success(
        "Evaluation report exported | path={}",
        report_path
    )

    # Log important columns, when present
    for index, row in result_df.iterrows():

        logger.info(
            "Evaluation sample | row={}",
            index + 1
        )

        for column in result_df.columns:

            if (
                column.endswith("/value")
                or column == "inputs"
                or column == "outputs"
            ):

                logger.info(
                    "{} = {}",
                    column,
                    row[column]
                )


# ---------------------------------------------------------
# 9. EXECUTE GENAI EVALUATION
# ---------------------------------------------------------

def execute_evaluation():

    start_time = time.perf_counter()

    logger.info(
        "Starting Healthcare FAQ GenAI evaluation"
    )

    try:

        # Configure MLflow
        configure_mlflow()

        # Validate dataset
        validate_dataset(
            evaluation_dataset
        )

        # Initialize scorers
        scorers = build_scorers()

        logger.info(
            "Evaluation execution started | mode={} | "
            "samples={} | scorers={}",
            EVALUATION_MODE,
            len(evaluation_dataset),
            len(scorers)
        )

        # Execute MLflow GenAI evaluation
        results = mlflow.genai.evaluate(

            data=evaluation_dataset,

            predict_fn=predict_fn,

            scorers=scorers

        )

        # Assess evaluation quality
        #quality_report = assess_quality(results)
        quality_report = assess_quality(
            evaluation_results=results,
            evaluation_mode="faq"
        )


        # Log aggregate metrics
        log_evaluation_metrics(
            results
        )

        # Log sample-wise results
        log_sample_results(
            results
        )

        execution_time = (
            time.perf_counter() - start_time
        )

        logger.info(
            "Final evaluation status: {}",
            quality_report.overall_status
        )

        logger.success(
            "Evaluation completed successfully | "
            "execution_time_seconds={:.2f}",
            execution_time
        )

        return results

    except Exception:

        logger.exception(
            "Healthcare FAQ GenAI evaluation failed"
        )

        raise


# ---------------------------------------------------------
# 10. APPLICATION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    execute_evaluation()
