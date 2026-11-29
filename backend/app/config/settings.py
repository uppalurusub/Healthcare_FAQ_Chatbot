import os
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from loguru import logger
from langchain_openai import ChatOpenAI
from langsmith import traceable,get_current_run_tree
from langchain_core.callbacks import BaseCallbackHandler
import threading
import mlflow

load_dotenv()



MODEL = os.getenv("model")
OPENROUTER_API_KEY = os.getenv("openrouter_api_key")
BASE_URL = os.getenv("base_url")

# OpenRouter pricing is model-dependent. Configure these values in USD per
# 1 million tokens for the exact model configured in the environment.
def _optional_price(env_name: str):
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return None
    try:
        price = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a numeric USD price per 1M tokens") from exc
    if price < 0:
        raise ValueError(f"{env_name} cannot be negative")
    return price


# Set these for the exact OpenRouter model. If absent, estimated cost is omitted.
INPUT_PRICE_PER_1M = _optional_price("LLM_INPUT_PRICE_PER_1M_USD")
OUTPUT_PRICE_PER_1M = _optional_price("LLM_OUTPUT_PRICE_PER_1M_USD")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_PATH = PROJECT_ROOT / "vectordb"
os.makedirs(VECTOR_DB_PATH, exist_ok=True)

LOG_DIR = PROJECT_ROOT / "logs"
os.makedirs(LOG_DIR, exist_ok=True)

REPORTS_DIR = PROJECT_ROOT / "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
PROTOCOL_DOCUMENT_PATH = DATA_DIR
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

class Settings:
    log_dir: str = str(LOG_DIR)
    model: str = MODEL
    vector_db_path: str = VECTOR_DB_PATH
    data_dir: str = DATA_DIR
    protocol_document_path: str  = PROTOCOL_DOCUMENT_PATH
    embedding_model: str = EMBEDDING_MODEL
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = TOP_K
    reports_dir: str = REPORTS_DIR

    def get_logger(self, name: str = __name__):
        return logger.bind(module=name)

    @staticmethod
    def get_model_client():

        if not MODEL:
            raise ValueError("Model is not configured")

        if not OPENROUTER_API_KEY:
            raise ValueError("API key is not configured")

        client = ChatOpenAI(
            model=MODEL,
            api_key=OPENROUTER_API_KEY,
            base_url=BASE_URL,
            temperature=0,
            max_tokens=int(
                os.getenv("LLM_MAX_TOKENS", "1200")
            ),

            # OpenRouter usage reporting.
            extra_body={
                "usage": {
                    "include": True
                }
            },

            # Required when using streaming.
            stream_usage=True,

            max_retries=2,
            timeout=120,
        )

        logger.success(
            f"LangChain ChatOpenAI initialized | "
            f"model={MODEL}"
        )

        return client


class LoggerManager:
    @staticmethod
    def info(message: str):
        logger.info(message)

    @staticmethod
    def warning(message: str):
        logger.warning(message)

    @staticmethod
    def error(message: str):
        logger.error(message)

    @staticmethod
    def debug(message: str):
        logger.debug(message)

    @staticmethod
    def critical(message: str):
        logger.critical(message)


logger.remove()
logger.add(
    sys.stdout,
    level="INFO",
    colorize=True,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    ),
)
logger.add(
    f"{LOG_DIR}/application.log",
    rotation="10 MB",
    retention="30 days",
    compression="zip",
    level="INFO",
    enqueue=True,
    backtrace=True,
    diagnose=True,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
)
logger.add(
    f"{LOG_DIR}/error.log",
    rotation="5 MB",
    retention="60 days",
    compression="zip",
    level="ERROR",
    enqueue=True,
    backtrace=True,
    diagnose=True,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
)

def _as_dict(value: Any) -> dict:
    """Convert common LangChain/Pydantic mapping-like objects to dictionaries."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump()
        except Exception:
            return {}
    if hasattr(value, "dict"):
        try:
            return value.dict()
        except Exception:
            return {}
    try:
        return dict(value) if value is not None else {}
    except (TypeError, ValueError):
        return {}


def _first_present(mapping: dict, *keys):
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


class LLMUsageCapture(BaseCallbackHandler):
    """
    Capture provider/LangChain usage from the completed LLM generation.

    Provider-reported cost is kept separate from configured-rate estimates.
    Missing values remain None rather than being represented as zero.
    """

    def __init__(self):
        self.data = {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "input_cost": None,
            "output_cost": None,
            "total_cost": None,
            "model_name": MODEL,
            "usage_source": "unavailable",
            "cost_source": "unavailable",
        }

    def _capture(self, response: Any) -> None:
        output = _as_dict(getattr(response, "llm_output", None))
        generations = getattr(response, "generations", None) or []

        message = None
        try:
            message = generations[0][0].message
        except (IndexError, AttributeError, TypeError):
            pass

        response_meta = _as_dict(getattr(message, "response_metadata", None))
        message_usage = _as_dict(getattr(message, "usage_metadata", None))

        # Providers/LangChain versions may expose usage under different keys.
        candidate_usages = [
            _as_dict(output.get("token_usage")),
            _as_dict(output.get("usage")),
            _as_dict(response_meta.get("token_usage")),
            _as_dict(response_meta.get("usage")),
            _as_dict(response_meta.get("usage_metadata")),
            message_usage,
        ]
        usage = {}
        for candidate in candidate_usages:
            usage.update({k: v for k, v in candidate.items() if v is not None})

        input_tokens = _first_present(
            usage, "input_tokens", "prompt_tokens", "input_token_count"
        )
        output_tokens = _first_present(
            usage, "output_tokens", "completion_tokens", "output_token_count"
        )
        total_tokens = _first_present(
            usage, "total_tokens", "total_token_count"
        )

        try:
            input_tokens = int(input_tokens) if input_tokens is not None else None
            output_tokens = int(output_tokens) if output_tokens is not None else None
            total_tokens = int(total_tokens) if total_tokens is not None else None
        except (TypeError, ValueError):
            input_tokens = output_tokens = total_tokens = None

        if total_tokens is None and (
            input_tokens is not None or output_tokens is not None
        ):
            total_tokens = (input_tokens or 0) + (output_tokens or 0)

        self.data["input_tokens"] = input_tokens
        self.data["output_tokens"] = output_tokens
        self.data["total_tokens"] = total_tokens

        # OpenRouter may return total cost and/or cost details. Do not infer
        # provider-reported input/output split if the provider did not return it.
        cost_details = _as_dict(usage.get("cost_details"))
        if not cost_details:
            cost_details = _as_dict(response_meta.get("cost_details"))

        provider_total_cost = _first_present(
            usage, "total_cost", "cost", "total_cost_usd"
        )
        if provider_total_cost is None:
            provider_total_cost = _first_present(
                response_meta, "total_cost", "cost", "total_cost_usd"
            )
        if provider_total_cost is None:
            provider_total_cost = _first_present(
                cost_details, "upstream_inference_cost", "total_cost"
            )

        provider_input_cost = _first_present(
            usage, "input_cost", "prompt_cost", "input_cost_usd"
        )
        if provider_input_cost is None:
            provider_input_cost = _first_present(
                cost_details, "upstream_inference_prompt_cost", "input_cost"
            )

        provider_output_cost = _first_present(
            usage, "output_cost", "completion_cost", "output_cost_usd"
        )
        if provider_output_cost is None:
            provider_output_cost = _first_present(
                cost_details,
                "upstream_inference_completions_cost",
                "output_cost",
            )

        def as_cost(value):
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        provider_total_cost = as_cost(provider_total_cost)
        provider_input_cost = as_cost(provider_input_cost)
        provider_output_cost = as_cost(provider_output_cost)

        model_name = (
            response_meta.get("model_name")
            or response_meta.get("model")
            or output.get("model_name")
            or output.get("model")
            or MODEL
        )
        self.data["model_name"] = model_name

        if input_tokens is not None or output_tokens is not None or total_tokens is not None:
            self.data["usage_source"] = "provider_response"

        if provider_total_cost is not None:
            self.data["total_cost"] = provider_total_cost
            self.data["cost_source"] = "provider_reported"
        if provider_input_cost is not None:
            self.data["input_cost"] = provider_input_cost
        if provider_output_cost is not None:
            self.data["output_cost"] = provider_output_cost

        # Calculate component estimates when exact model rates are configured.
        # If the provider supplied a total, preserve it as authoritative while
        # clearly labelling the input/output split as estimated.
        rates_available = (
            INPUT_PRICE_PER_1M is not None
            and OUTPUT_PRICE_PER_1M is not None
            and input_tokens is not None
            and output_tokens is not None
        )
        if rates_available and (
            self.data["input_cost"] is None or self.data["output_cost"] is None
        ):
            estimated_input = input_tokens * INPUT_PRICE_PER_1M / 1_000_000
            estimated_output = output_tokens * OUTPUT_PRICE_PER_1M / 1_000_000

            if self.data["input_cost"] is None:
                self.data["input_cost"] = estimated_input
            if self.data["output_cost"] is None:
                self.data["output_cost"] = estimated_output

            if provider_total_cost is None:
                self.data["total_cost"] = (
                    self.data["input_cost"] + self.data["output_cost"]
                )
                self.data["cost_source"] = "configured_rate_estimate"
            else:
                self.data["cost_source"] = "provider_total_with_estimated_split"

        # If provider reports a total but no component rates are configured,
        # preserve the provider total and leave component costs unavailable.
        logger.info(
            "LLM usage captured | model={} | usage_source={} | cost_source={}",
            self.data["model_name"],
            self.data["usage_source"],
            self.data["cost_source"],
        )

    def on_llm_end(self, response, **kwargs):
        self._capture(response)

    def on_llm_error(self, error, **kwargs):
        logger.warning("LLM invocation failed before usage could be fully captured: {}", error)


settings = Settings()