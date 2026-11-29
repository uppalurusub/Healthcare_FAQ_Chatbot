import os
import time
from datetime import datetime

import mlflow

from app.config.settings import settings
from app.implementations.healthcare_impl import HealthcareImplementation

logger = settings.get_logger()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "Healthcare_FAQ_ChatBot_Interface"))


def _to_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _normalise_usage(raw):
    raw = _dict(raw)
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
        "input_cost": ("input_cost", "input_cost_usd", "prompt_cost"),
        "output_cost": ("output_cost", "output_cost_usd", "completion_cost"),
        "total_cost": ("total_cost", "total_cost_usd", "cost"),
        "model_name": ("model_name", "model", "model_id"),
        "usage_source": ("usage_source", "source"),
        "cost_source": ("cost_source",),
    }
    result = {}
    for target, keys in aliases.items():
        for key in keys:
            if raw.get(key) is not None:
                result[target] = raw[key]
                break

    if "total_tokens" not in result:
        i, o = _to_float(result.get("input_tokens")), _to_float(result.get("output_tokens"))
        if i is not None or o is not None:
            result["total_tokens"] = (i or 0) + (o or 0)

    if "total_cost" not in result:
        i, o = _to_float(result.get("input_cost")), _to_float(result.get("output_cost"))
        if i is not None and o is not None:
            result["total_cost"] = i + o

    if "usage_source" not in result and any(
        result.get(k) is not None for k in ("input_tokens", "output_tokens", "total_tokens")
    ):
        result["usage_source"] = "response_llm_usage_metadata"
    return result


def _merge_usage(primary, fallback):
    # Response metadata wins; implementation callback fills only missing fields.
    merged = _normalise_usage(fallback)
    merged.update({k: v for k, v in _normalise_usage(primary).items() if v is not None})
    return merged


def _publish_telemetry(usage, timings, elapsed_seconds):
    metric_map = {
        "input_tokens": "input_tokens",
        "output_tokens": "output_tokens",
        "total_tokens": "total_tokens",
        "input_cost_usd": "input_cost",
        "output_cost_usd": "output_cost",
        "total_cost_usd": "total_cost",
    }
    metrics = {}
    for metric, key in metric_map.items():
        value = _to_float(usage.get(key))
        if value is not None:
            metrics[metric] = value

    metrics["execution_time_seconds"] = float(elapsed_seconds)
    for name, value in _dict(timings).items():
        numeric = _to_float(value)
        if numeric is not None:
            metrics[str(name)] = numeric

    # Missing usage is omitted, not falsely logged as zero.
    for name, value in metrics.items():
        mlflow.log_metric(name, value)

    usage_source = str(usage.get("usage_source") or "unavailable")
    cost_source = str(usage.get("cost_source") or "unavailable")
    model_name = str(usage.get("model_name") or os.getenv("model") or "unknown")

    mlflow.set_tag("usage_source", usage_source)
    mlflow.set_tag("cost_source", cost_source)
    mlflow.set_tag("llm_model", model_name)

    span = mlflow.get_current_active_span()
    if span is not None:
        span.set_attributes({
            **metrics,
            "usage_source": usage_source,
            "cost_source": cost_source,
            "llm_model": model_name,
        })
    else:
        logger.warning("No active MLflow span; Run metrics logged without Trace attributes")

    tags = {
        "usage_source": usage_source,
        "cost_source": cost_source,
        "llm_model": model_name,
    }
    for key in (
        "input_tokens", "output_tokens", "total_tokens",
        "input_cost_usd", "output_cost_usd", "total_cost_usd",
    ):
        if key in metrics:
            tags[key] = str(metrics[key])
    mlflow.update_current_trace(tags=tags)

    logger.info(
        "Telemetry published | usage_source={} | cost_source={} | model={} | metrics={}",
        usage_source, cost_source, model_name, sorted(metrics.keys())
    )


class HealthcareService:
    def __init__(self):
        logger.info("Initializing Healthcare Service")
        self.healthcare_impl = HealthcareImplementation()
        logger.success("Healthcare Service Initialized")

    @mlflow.trace(name="healthcare_faq_request")
    async def ask_question(self, question: str, session_id: str, user_id: str) -> dict:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")
        if not session_id:
            raise ValueError("Session ID cannot be empty")

        mlflow.update_current_trace(metadata={
            "mlflow.trace.session": str(session_id),
            "mlflow.trace.user": str(user_id),
        })

        started_at = datetime.now()
        started = time.perf_counter()
        run_name = f"Healthcare_FAQ_{started_at.strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            mlflow.log_param("start_time", started_at.strftime("%Y-%m-%d %H:%M:%S"))
            mlflow.log_param("session_id", session_id)
            mlflow.set_tag("source", "FastAPI")
            mlflow.set_tag("endpoint", "healthcare/faq")
            mlflow.set_tag("framework", "LangChain")
            mlflow.set_tag("provider", "OpenRouter")
            mlflow.set_tag(
                "langsmith_project",
                os.getenv("LANGCHAIN_PROJECT", "healthcare-faq-chatbot"),
            )

            response = await self.healthcare_impl.process_question(
                question=question, session_id=session_id
            )

            response_dict = _dict(response)
            metadata = _dict(response_dict.get("metadata"))
            response_usage = _dict(metadata.get("llm_usage"))

            # Critical fix: do not overwrite response usage with an empty
            # implementation.last_usage dictionary.
            implementation_usage = getattr(self.healthcare_impl, "last_usage", {}) or {}
            usage = _merge_usage(response_usage, implementation_usage)

            timings = dict(getattr(self.healthcare_impl, "last_timings", {}) or {})
            timings.update({
                k: v for k, v in _dict(metadata.get("timings")).items()
                if v is not None
            })

            elapsed = time.perf_counter() - started
            _publish_telemetry(usage, timings, elapsed)

            mlflow.log_param(
                "response_status",
                str(response_dict.get("status", "SUCCESS")),
            )

        logger.success("Request completed | session_id={}", session_id)
        return response
