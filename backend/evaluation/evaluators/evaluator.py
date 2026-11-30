
"""
Module: evaluation/evaluators/evaluator.py

Purpose:
    Execute Healthcare FAQ predictions and collect
    OpenRouter token usage and cost for the evaluation run.
"""

import os
import time
from threading import Lock
from openai import OpenAI
from dotenv import load_dotenv
from loguru import logger

from app.config.settings import settings
from evaluation.metrics.cost_metrics import build_cost_metrics
import mlflow


load_dotenv()

OPENROUTER_API_KEY = (
    os.getenv("OPENROUTER_API_KEY")
    or os.getenv("openrouter_api_key")
)

OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    os.getenv("base_url", "https://openrouter.ai/api/v1"),
)

MODEL_NAME = os.getenv(
    "LLM_MODEL",
    "meta-llama/llama-3.3-70b-instruct",
)

if not OPENROUTER_API_KEY:
    raise ValueError("OpenRouter API key is missing")

if not MODEL_NAME:
    raise ValueError("LLM model name is missing")

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)

logger.success(
    "Evaluation LLM initialized | model={}",
    MODEL_NAME,
)

# ---------------------------------------------------------
# Evaluation-level usage collector
# ---------------------------------------------------------

_prediction_cost_records = []
_prediction_cost_lock = Lock()


def reset_prediction_costs():
    """Clear collected prediction costs before a new evaluation."""
    with _prediction_cost_lock:
        _prediction_cost_records.clear()

    logger.info("Prediction cost collector reset")


def get_prediction_costs():
    """Return a snapshot of collected prediction costs."""
    with _prediction_cost_lock:
        return list(_prediction_cost_records)




def predict_fn(question: str) -> str:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    start_time = time.perf_counter()

    logger.info(
        "GenAI evaluation prediction started | model={}",
        MODEL_NAME,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a knowledgeable healthcare FAQ "
                        "assistant. Provide accurate, clear and "
                        "relevant answers. Do not invent medical "
                        "facts. Clearly state limitations when "
                        "information is uncertain."
                    ),
                },
                {
                    "role": "user",
                    "content": question,
                },
            ],
            temperature=0,
        )

        execution_time = time.perf_counter() - start_time

        # Build usage metrics from the actual provider response.
        # Do not log here: an active MLflow run is not guaranteed.
        cost_metrics = build_cost_metrics(
            response=response,
            execution_time_seconds=execution_time,
        )

        # Collect each prediction invocation.
        with _prediction_cost_lock:
            _prediction_cost_records.append(cost_metrics)

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("LLM returned an empty response")

        logger.success(
            "Prediction completed | "
            "tokens={} | cost_usd={:.15f} | "
            "source={} | execution_time={:.3f}s",
            cost_metrics.total_tokens,
            cost_metrics.total_cost_usd,
            cost_metrics.cost_source,
            execution_time,
        )

        logger.success("GenAI evaluation prediction completed")

        return answer

    except Exception:
        logger.exception("GenAI evaluation prediction failed")
        raise
