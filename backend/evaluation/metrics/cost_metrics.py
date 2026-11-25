
"""
Module: cost_metrics.py

Purpose:
    Capture, calculate and track GenAI token usage and cost.

Framework:
    MLflow 3.18.0
    OpenRouter
    LangChain
    Loguru

Metrics:
    input_tokens
    output_tokens
    total_tokens
    input_cost_usd
    output_cost_usd
    total_cost_usd
    llm_call_count
    execution_time_seconds
    cost_per_request_usd
    cost_source

Important:
    Prefer actual OpenRouter usage.cost.
    Use configured rate estimates only when explicitly enabled.
"""

import os
import json
import math

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import mlflow

from app.config.settings import settings
logger = settings.get_logger()

from dotenv import load_dotenv

cost_metric = settings.reports_dir / "cost_metrics.json" 
# =========================================================
# 1. ENVIRONMENT CONFIGURATION
# =========================================================

load_dotenv()

# OpenRouter model
LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "meta-llama/llama-3.3-70b-instruct"
)

# Enable rate-based estimation only when required.
ENABLE_COST_ESTIMATION = (
    os.getenv(
        "ENABLE_COST_ESTIMATION",
        "false"
    ).lower() == "true"
)

# Pricing is expressed in USD per 1 million tokens.
# Configure these values using the actual model pricing.
INPUT_COST_PER_MILLION = float(
    os.getenv(
        "INPUT_COST_PER_MILLION",
        "0.10"
    )
)

OUTPUT_COST_PER_MILLION = float(
    os.getenv(
        "OUTPUT_COST_PER_MILLION",
        "0.32"
    )
)

# Report location
REPORT_DIRECTORY = Path(
    settings.reports_dir
)

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# 2. COST DATA STRUCTURE
# =========================================================

@dataclass
class CostMetrics:

    model_name: str

    input_tokens: int

    output_tokens: int

    total_tokens: int

    input_cost_usd: float

    output_cost_usd: float

    total_cost_usd: float

    llm_call_count: int

    execution_time_seconds: float

    cost_source: str

    provider_request_id: str | None = None


# =========================================================
# 3. SAFE VALUE EXTRACTION
# =========================================================

def get_value(
    obj: Any,
    key: str,
    default: Any = None
) -> Any:

    """
    Extract values from dictionaries or objects.
    """

    if isinstance(obj, dict):

        return obj.get(
            key,
            default
        )

    return getattr(
        obj,
        key,
        default
    )


def to_non_negative_int(
    value: Any
) -> int:

    """
    Convert token usage into a non-negative integer.
    """

    if value is None:

        return 0

    try:

        result = int(value)

        return max(
            result,
            0
        )

    except (TypeError, ValueError, OverflowError):

        return 0


def to_non_negative_float(
    value: Any
) -> float | None:

    """
    Convert a cost value into a finite non-negative float.
    """

    if value is None:

        return None

    try:

        result = float(value)

        if not math.isfinite(result) or result < 0:

            return None

        return result

    except (TypeError, ValueError, OverflowError):

        return None


# =========================================================
# 4. EXTRACT OPENROUTER / LANGCHAIN USAGE
# =========================================================

def extract_usage(
    response: Any
) -> dict[str, Any]:

    """
    Extract usage from:

    A. OpenRouter / OpenAI response:
       response.usage.prompt_tokens
       response.usage.completion_tokens
       response.usage.total_tokens
       response.usage.cost

    B. LangChain AIMessage:
       response.usage_metadata
       response.response_metadata.token_usage
       response.response_metadata.usage

    Returns normalized usage information.
    """

    logger.debug(
        "Extracting LLM usage | model={}",
        LLM_MODEL
    )

    usage = get_value(
        response,
        "usage"
    )

    response_metadata = get_value(
        response,
        "response_metadata",
        {}
    ) or {}

    usage_metadata = get_value(
        response,
        "usage_metadata",
        {}
    ) or {}

    # LangChain/OpenAI-compatible metadata fallback
    if not usage:

        usage = (
            get_value(
                response_metadata,
                "token_usage"
            )
            or get_value(
                response_metadata,
                "usage"
            )
            or usage_metadata
        )

    # Token counts
    input_tokens = get_value(
        usage,
        "prompt_tokens"
    )

    if input_tokens is None:

        input_tokens = get_value(
            usage,
            "input_tokens"
        )

    if input_tokens is None:

        input_tokens = get_value(
            usage,
            "input"
        )

    output_tokens = get_value(
        usage,
        "completion_tokens"
    )

    if output_tokens is None:

        output_tokens = get_value(
            usage,
            "output_tokens"
        )

    if output_tokens is None:

        output_tokens = get_value(
            usage,
            "output"
        )

    total_tokens = get_value(
        usage,
        "total_tokens"
    )

    input_tokens = to_non_negative_int(
        input_tokens
    )

    output_tokens = to_non_negative_int(
        output_tokens
    )

    if total_tokens is None:

        total_tokens = (
            input_tokens + output_tokens
        )

    else:

        total_tokens = to_non_negative_int(
            total_tokens
        )

    # OpenRouter provider-reported cost
    cost = get_value(
        usage,
        "cost"
    )

    if cost is None:

        cost_details = get_value(
            usage,
            "cost_details",
            {}
        ) or {}

        cost = get_value(
            cost_details,
            "upstream_inference_cost"
        )

    actual_cost = to_non_negative_float(
        cost
    )

    request_id = (
        get_value(response, "id")
        or get_value(response_metadata, "id")
    )

    return {

        "input_tokens": input_tokens,

        "output_tokens": output_tokens,

        "total_tokens": total_tokens,

        "actual_cost_usd": actual_cost,

        "provider_request_id": request_id,

        "usage_available": (
            input_tokens > 0
            or output_tokens > 0
            or total_tokens > 0
        )
    }


# =========================================================
# 5. CALCULATE TOKEN COST
# =========================================================

def calculate_token_cost(
    input_tokens: int,
    output_tokens: int
) -> dict[str, float]:

    """
    Calculate estimated input and output costs.

    Pricing:
        USD per 1 million tokens.
    """

    input_cost = (
        input_tokens
        * INPUT_COST_PER_MILLION
        / 1_000_000
    )

    output_cost = (
        output_tokens
        * OUTPUT_COST_PER_MILLION
        / 1_000_000
    )

    return {

        "input_cost_usd": input_cost,

        "output_cost_usd": output_cost,

        "total_cost_usd": (
            input_cost + output_cost
        )
    }


# =========================================================
# 6. BUILD COST METRICS
# =========================================================

def build_cost_metrics(
    response: Any,
    execution_time_seconds: float = 0.0
) -> CostMetrics:

    """
    Build a normalized cost metrics record.

    Cost source:
        openrouter_actual
        configured_rate_estimate
        unavailable
    """

    usage = extract_usage(
        response
    )

    input_tokens = usage[
        "input_tokens"
    ]

    output_tokens = usage[
        "output_tokens"
    ]

    total_tokens = usage[
        "total_tokens"
    ]

    actual_cost = usage[
        "actual_cost_usd"
    ]

    input_cost = 0.0
    output_cost = 0.0
    total_cost = 0.0

    # Prefer actual provider-reported cost.
    if actual_cost is not None:

        total_cost = actual_cost

        # Do not fabricate a split between input and output costs.
        input_cost = 0.0
        output_cost = 0.0

        cost_source = "openrouter_actual"

    # Estimate only when explicitly enabled and rates exist.
    elif (
        ENABLE_COST_ESTIMATION
        and (
            INPUT_COST_PER_MILLION > 0
            or OUTPUT_COST_PER_MILLION > 0
        )
    ):

        estimated_cost = calculate_token_cost(
            input_tokens,
            output_tokens
        )

        input_cost = estimated_cost[
            "input_cost_usd"
        ]

        output_cost = estimated_cost[
            "output_cost_usd"
        ]

        total_cost = estimated_cost[
            "total_cost_usd"
        ]

        cost_source = "configured_rate_estimate"

    else:

        cost_source = "unavailable"

        if not usage["usage_available"]:

            logger.warning(
                "LLM token usage unavailable | "
                "model={}",
                LLM_MODEL
            )

    if execution_time_seconds < 0:

        raise ValueError(
            "Execution time cannot be negative"
        )

    metrics = CostMetrics(

        model_name=LLM_MODEL,

        input_tokens=input_tokens,

        output_tokens=output_tokens,

        total_tokens=total_tokens,

        input_cost_usd=input_cost,

        output_cost_usd=output_cost,

        total_cost_usd=total_cost,

        llm_call_count=1,

        execution_time_seconds=execution_time_seconds,

        cost_source=cost_source,

        provider_request_id=usage[
            "provider_request_id"
        ]
    )

    logger.info(
        "LLM cost metrics | "
        "input_tokens={} | "
        "output_tokens={} | "
        "total_tokens={} | "
        "total_cost_usd={} | "
        "source={}",
        metrics.input_tokens,
        metrics.output_tokens,
        metrics.total_tokens,
        metrics.total_cost_usd,
        metrics.cost_source
    )

    return metrics


# =========================================================
# 7. LOG COST METRICS TO MLFLOW
# =========================================================

def log_cost_metrics(
    metrics: CostMetrics,
    run_id: str | None = None,
    step: int = 0
) -> None:

    """
    Log cost and token metrics to an existing MLflow run.

    If run_id is supplied, log explicitly to that run.
    Otherwise, use the active MLflow run.

    This function does not create an evaluation run
    automatically.
    """

    try:

        active_run = mlflow.active_run()

        if run_id is None and active_run is None:

            logger.warning(
                "No active MLflow run found. "
                "Cost metrics were not logged."
            )

            return

        metric_values = {

            "cost/input_tokens": float(
                metrics.input_tokens
            ),

            "cost/output_tokens": float(
                metrics.output_tokens
            ),

            "cost/total_tokens": float(
                metrics.total_tokens
            ),

            "cost/input_cost_usd": float(
                #metrics.input_cost_usd
                f"{metrics.input_cost_usd:.20f}"
                #metrics.input_cost_usd * 1_000_000
            ),

            "cost/output_cost_usd": float(
                #metrics.output_cost_usd
                f"{metrics.output_cost_usd:.20f}"
                #metrics.output_cost_usd * 1_000_000
            ),

            "cost/total_cost_usd": float(
                #metrics.total_cost_usd
                f"{metrics.total_cost_usd:.20f}"
                #metrics.total_cost_usd * 1_000_000
            ),

            "cost/llm_call_count": float(
                metrics.llm_call_count
            ),

            "cost/execution_time_seconds": float(
                metrics.execution_time_seconds
            )
        }

        if run_id:

            mlflow.log_metrics(
                metric_values,
                run_id=run_id,
                step=step,
                synchronous=True
            )

        else:

            mlflow.log_metrics(
                metric_values,
                step=step,
                synchronous=True
            )

        # Cost source is categorical metadata, not a numeric metric.
        if active_run is not None and run_id is None:

            mlflow.set_tag(
                "cost.source",
                metrics.cost_source
            )

            mlflow.set_tag(
                "cost.model",
                metrics.model_name
            )

        elif run_id:

            from mlflow.tracking import MlflowClient

            client = MlflowClient()

            client.set_tag(
                run_id,
                "cost.source",
                metrics.cost_source
            )

            client.set_tag(
                run_id,
                "cost.model",
                metrics.model_name
            )

        logger.success(
            "Cost metrics logged to MLflow | run_id={}",
            run_id or active_run.info.run_id
        )

    except Exception:

        logger.exception(
            "Failed to log cost metrics to MLflow"
        )

        raise


# =========================================================
# 8. EXPORT COST REPORT
# =========================================================

def export_cost_report(
    metrics: CostMetrics,
    output_path: str | None = None
) -> str:

    """
    Export cost metrics to JSON.
    """

    if output_path is None:

        output_path = str(
            cost_metric
        )

    try:

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                asdict(metrics),
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.success(
            "Cost report exported | path={}",
            output_path
        )

        return output_path

    except Exception:

        logger.exception(
            "Cost report export failed"
        )

        raise


# =========================================================
# 9. MAIN COST METRICS ENTRY POINT
# =========================================================

def track_cost(
    response: Any,
    execution_time_seconds: float = 0.0,
    run_id: str | None = None,
    step: int = 0,
    export_report: bool = True
) -> CostMetrics:

    """
    Main entry point.

    Usage:
        metrics = track_cost(
            response=response,
            execution_time_seconds=2.5
        )
    """

    logger.info(
        "Starting LLM cost tracking"
    )

    try:

        # Step 1: Build metrics from actual response.
        metrics = build_cost_metrics(
            response=response,
            execution_time_seconds=execution_time_seconds
        )

        # Step 2: Log metrics to MLflow.
        log_cost_metrics(
            metrics=metrics,
            run_id=run_id,
            step=step
        )

        # Step 3: Export cost report.
        if export_report:

            export_cost_report(
                metrics
            )

        logger.success(
            "LLM cost tracking completed | "
            "total_tokens={} | "
            "total_cost_usd={} | "
            "source={}",
            metrics.total_tokens,
            metrics.total_cost_usd,
            metrics.cost_source
        )

        return metrics

    except Exception:

        logger.exception(
            "LLM cost tracking failed"
        )

        raise
