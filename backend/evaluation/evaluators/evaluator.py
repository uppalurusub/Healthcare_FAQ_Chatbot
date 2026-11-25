
import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

from app.config.settings import settings
logger = settings.get_logger()

from evaluation.metrics.cost_metrics import track_cost
import time

OPENROUTER_API_KEY = os.getenv("openrouter_api_key")
OPENROUTER_BASE_URL = os.getenv(
    "base_url",
    "https://openrouter.ai/api/v1"
)

MODEL_NAME = os.getenv(
    "LLM_MODEL",
    "meta-llama/llama-3.3-70b-instruct"
)

# Validate configuration before creating client
if not OPENROUTER_API_KEY:
    raise ValueError("OpenRouter API key is missing")

if not MODEL_NAME:
    raise ValueError("LLM model name is missing")

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL
)

logger.success(
    f"Evaluation LLM initialized | model={MODEL_NAME}"
)


def predict_fn(question: str) -> str:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    start_time = time.perf_counter()

    logger.info(
        f"GenAI evaluation prediction started | "
        f"model={MODEL_NAME}"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable healthcare "
                    "FAQ assistant. Provide accurate, "
                    "clear and relevant answers."
                )
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    execution_time = (
        time.perf_counter() - start_time
    )

    # Capture actual provider usage
    cost_metrics = track_cost(
            response=response,
            execution_time_seconds=execution_time,
            export_report=False
        )

    answer = response.choices[0].message.content

    logger.success(
            "Prediction completed | "
            "tokens={} | cost_usd={}",
            cost_metrics.total_tokens,
            cost_metrics.total_cost_usd
        )

    if not answer:
        raise ValueError("LLM returned an empty response")

    logger.success(
        "GenAI evaluation prediction completed"
    )

    return answer
