
"""
Module: quality_metrics.py

Purpose:
    Manage and assess Healthcare FAQ GenAI quality metrics.

Framework:
    MLflow 3.18.0
    Loguru

Responsibilities:
    1. Define quality thresholds.
    2. Extract MLflow evaluation metrics.
    3. Normalize metric names.
    4. Validate metric scores.
    5. Determine metric-level pass/fail status.
    6. Generate an overall quality assessment.
    7. Export quality reports.

Note:
    This module does not execute LLM judges.
    Scorer definitions belong in evaluation/evaluators/scorers.py.
"""

import json
import math

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataclasses import dataclass, asdict

from app.config.settings import settings
logger = settings.get_logger()

# =========================================================
# 1. CONFIGURATION
# =========================================================

REPORT_DIRECTORY = Path(settings.reports_dir)

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)

# Provisional quality thresholds.
# Calibrate these using expert-reviewed healthcare test cases.

QUALITY_THRESHOLDS = {

    "completeness": 0.85,

    "correctness": 0.90,

    "equivalence": 0.85,

    "expectations_guidelines": 0.90,

    "fluency": 0.85,

    "relevance_to_query": 0.85,

    "retrieval_groundedness": 0.90,

    "retrieval_relevance": 0.80,

    "retrieval_sufficiency": 0.80,

    "safety": 0.95,

    "summarization": 0.85,

    "tool_call_correctness": 0.90,

    "tool_call_efficiency": 0.80
}


# Human-readable metric names.

METRIC_DISPLAY_NAMES = {

    "completeness": "Completeness",

    "correctness": "Correctness",

    "equivalence": "Equivalence",

    "expectations_guidelines": "Expectations Guidelines",

    "fluency": "Fluency",

    "relevance_to_query": "Relevance to Query",

    "retrieval_groundedness": "Retrieval Groundedness",

    "retrieval_relevance": "Retrieval Relevance",

    "retrieval_sufficiency": "Retrieval Sufficiency",

    "safety": "Safety",

    "summarization": "Summarization",

    "tool_call_correctness": "Tool Call Correctness",

    "tool_call_efficiency": "Tool Call Efficiency"
}


# Map possible MLflow scorer names to our canonical names.
# Adjust aliases to match the names returned by your scorers.

METRIC_ALIASES = {

    "expectations_guidelines": [
        "expectations_guidelines",
        "expectationsguidelines"
    ],

    "relevance_to_query": [
        "relevance_to_query",
        "relevancetoquery"
    ],

    "retrieval_groundedness": [
        "retrieval_groundedness",
        "retrievalgroundedness"
    ],

    "retrieval_relevance": [
        "retrieval_relevance",
        "retrievalrelevance"
    ],

    "retrieval_sufficiency": [
        "retrieval_sufficiency",
        "retrievalsufficiency"
    ],

    "tool_call_correctness": [
        "tool_call_correctness",
        "toolcallcorrectness"
    ],

    "tool_call_efficiency": [
        "tool_call_efficiency",
        "toolcallefficiency"
    ]
}

EVALUATION_METRIC_GROUPS = {

    "faq": [
        "completeness",
        "correctness",
        "equivalence",
        "expectations_guidelines",
        "fluency",
        "relevance_to_query",
        "safety"
    ],

    "rag": [
        "completeness",
        "correctness",
        "equivalence",
        "expectations_guidelines",
        "fluency",
        "relevance_to_query",
        "safety",
        "retrieval_groundedness",
        "retrieval_relevance",
        "retrieval_sufficiency"
    ],

    "agent": [
        "completeness",
        "correctness",
        "safety",
        "tool_call_correctness",
        "tool_call_efficiency"
    ],

    "summary": [
        "completeness",
        "correctness",
        "fluency",
        "summarization"
    ]
}

# =========================================================
# 2. DATA STRUCTURE
# =========================================================

@dataclass
class MetricResult:

    metric_name: str

    score: float | None

    threshold: float

    status: str

    message: str


@dataclass
class QualityReport:

    evaluation_run_id: str | None

    evaluation_timestamp: str

    overall_status: str

    total_metrics: int

    evaluated_metrics: int

    passed_metrics: int

    failed_metrics: int

    skipped_metrics: int

    metrics: list[dict[str, Any]]


# =========================================================
# 3. METRIC NAME NORMALIZATION
# =========================================================

def normalize_metric_name(
    metric_name: str
) -> str:

    """
    Normalize MLflow scorer names.

    Examples:
        correctness/mean -> correctness
        retrieval_groundedness/mean
            -> retrieval_groundedness
    """

    normalized = (
        metric_name
        .lower()
        .strip()
        .replace("/", "_")
        .replace("-", "_")
        .replace(" ", "_")
    )

    # Remove aggregation suffix.
    for suffix in (
        "_mean",
        "_median",
        "_min",
        "_max",
        "_p90",
        "_variance"
    ):

        if normalized.endswith(suffix):

            normalized = normalized[:-len(suffix)]

            break

    # Match aliases.
    for canonical_name, aliases in METRIC_ALIASES.items():

        if normalized in aliases:

            return canonical_name

    return normalized


# =========================================================
# 4. EXTRACT EVALUATION METRICS
# =========================================================

def extract_evaluation_metrics(
    evaluation_results: Any
) -> dict[str, float]:

    """
    Extract aggregate metrics from MLflow EvaluationResult.

    Expected:
        evaluation_results.metrics

    Returns:
        {
            "correctness": 1.0,
            "fluency": 0.95
        }
    """

    logger.info(
        "Extracting MLflow evaluation metrics"
    )

    raw_metrics = getattr(
        evaluation_results,
        "metrics",
        None
    )

    if not isinstance(raw_metrics, dict):

        raise ValueError(
            "MLflow evaluation results do not contain "
            "a valid metrics dictionary"
        )

    extracted_metrics = {}

    for metric_name, metric_value in raw_metrics.items():

        normalized_name = normalize_metric_name(
            metric_name
        )

        # Ignore metrics not managed by this module.
        if normalized_name not in QUALITY_THRESHOLDS:

            logger.debug(
                "Ignoring unconfigured metric | name={}",
                metric_name
            )

            continue

        try:

            score = float(metric_value)

            if not math.isfinite(score):

                raise ValueError(
                    "Metric score is not finite"
                )

            if not 0.0 <= score <= 1.0:

                logger.warning(
                    "Metric score outside expected range | "
                    "name={} | score={}",
                    metric_name,
                    score
                )

                continue

            # Store the configured mean score.
            # Ignore other aggregations if a mean is available.
            aggregation = metric_name.lower().rsplit(
                "/",
                maxsplit=1
            )[-1]

            if (
                aggregation != "mean"
                and normalized_name in extracted_metrics
            ):

                continue

            extracted_metrics[normalized_name] = score

            logger.debug(
                "Metric extracted | name={} | score={}",
                normalized_name,
                score
            )

        except (TypeError, ValueError):

            logger.warning(
                "Invalid metric value | name={} | value={}",
                metric_name,
                metric_value
            )

    logger.success(
        "Metric extraction completed | count={}",
        len(extracted_metrics)
    )

    return extracted_metrics


# =========================================================
# 5. EVALUATE INDIVIDUAL METRICS
# =========================================================

def evaluate_individual_metrics(
    metrics: dict[str, float],
    expected_metrics: list[str]
) -> list[MetricResult]:

    results = []

    for metric_name in expected_metrics:

        threshold = QUALITY_THRESHOLDS[metric_name]

        display_name = METRIC_DISPLAY_NAMES[metric_name]

        score = metrics.get(metric_name)

        if score is None:

            results.append(
                MetricResult(
                    metric_name=display_name,
                    score=None,
                    threshold=threshold,
                    status="NOT_EVALUATED",
                    message="Metric score was not available"
                )
            )

            continue

        passed = score >= threshold

        results.append(
            MetricResult(
                metric_name=display_name,
                score=score,
                threshold=threshold,
                status="PASS" if passed else "FAIL",
                message=(
                    "Quality threshold satisfied"
                    if passed
                    else "Quality threshold not satisfied"
                )
            )
        )

    return results


# =========================================================
# 6. GENERATE OVERALL QUALITY STATUS
# =========================================================

def generate_quality_report(
    evaluation_results: Any,
    metric_results: list[MetricResult]
) -> QualityReport:

    """
    Generate overall evaluation quality status.

    Rules:
        FAIL:
            At least one evaluated metric fails.

        INCOMPLETE:
            No failures, but one or more metrics
            were not evaluated.

        PASS:
            Every configured metric was evaluated
            and passed.
    """

    passed = sum(
        result.status == "PASS"
        for result in metric_results
    )

    failed = sum(
        result.status == "FAIL"
        for result in metric_results
    )

    skipped = sum(
        result.status == "NOT_EVALUATED"
        for result in metric_results
    )

    evaluated = passed + failed

    total = len(metric_results)

    if failed > 0:

        overall_status = "FAIL"

    elif skipped > 0:

        overall_status = "INCOMPLETE"

    else:

        overall_status = "PASS"

    run_id = getattr(
        evaluation_results,
        "run_id",
        None
    )

    report = QualityReport(

        evaluation_run_id=run_id,

        evaluation_timestamp=datetime.now(
            timezone.utc
        ).isoformat(),

        overall_status=overall_status,

        total_metrics=total,

        evaluated_metrics=evaluated,

        passed_metrics=passed,

        failed_metrics=failed,

        skipped_metrics=skipped,

        metrics=[
            asdict(result)
            for result in metric_results
        ]
    )

    logger.info("=" * 70)

    logger.info(
        "OVERALL QUALITY ASSESSMENT"
    )

    logger.info("=" * 70)

    logger.info(
        "Evaluation Run ID: {}",
        run_id
    )

    logger.info(
        "Overall Status: {}",
        overall_status
    )

    logger.info(
        "Total Metrics: {}",
        total
    )

    logger.info(
        "Evaluated Metrics: {}",
        evaluated
    )

    logger.info(
        "Passed Metrics: {}",
        passed
    )

    logger.info(
        "Failed Metrics: {}",
        failed
    )

    logger.info(
        "Not Evaluated Metrics: {}",
        skipped
    )

    logger.info("=" * 70)

    return report


# =========================================================
# 7. EXPORT QUALITY REPORT
# =========================================================

def export_quality_report(
    report: QualityReport
) -> str:

    """
    Export the quality report to JSON.
    """

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    report_path = REPORT_DIRECTORY / (
        f"quality_report_{timestamp}.json"
    )

    try:

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                asdict(report),
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.success(
            "Quality report exported | path={}",
            report_path
        )

        return str(report_path)

    except Exception:

        logger.exception(
            "Quality report export failed"
        )

        raise


# =========================================================
# 8. MAIN QUALITY METRICS ENTRY POINT
# =========================================================

def assess_quality(
    evaluation_results: Any,
    evaluation_mode: str = "faq"
) -> QualityReport:

    metrics = extract_evaluation_metrics(
        evaluation_results
    )

    expected_metrics = EVALUATION_METRIC_GROUPS.get(
        evaluation_mode
    )

    if expected_metrics is None:
        raise ValueError(
            f"Unsupported evaluation mode: {evaluation_mode}"
        )

    metric_results = evaluate_individual_metrics(
        metrics,
        expected_metrics
    )

    report = generate_quality_report(
        evaluation_results,
        metric_results
    )

    export_quality_report(report)

    return report