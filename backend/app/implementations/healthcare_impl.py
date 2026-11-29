from app.config.settings import settings,LLMUsageCapture
logger = settings.get_logger()

from app.memory.chat_memory import chat_memory
from app.agents.healthcare_agent import healthcare_agent
from app.prompts.healthcare_prompt import healthcare_prompt
from contextvars import ContextVar
_request_usage = ContextVar("healthcare_request_usage", default=None)
_request_timings = ContextVar("healthcare_request_timings", default=None)
from collections.abc import Mapping

def _normalise_usage(raw):
    data = dict(raw) if isinstance(raw, Mapping) else {}
    result = {}
    for key in (
        "input_tokens", "output_tokens", "total_tokens",
        "input_cost", "output_cost", "total_cost",
        "model_name", "usage_source", "cost_source",
    ):
        if data.get(key) is not None:
            result[key] = data[key]

    if "total_tokens" not in result and all(
        key in result for key in ("input_tokens", "output_tokens")
    ):
        result["total_tokens"] = (
            int(result["input_tokens"]) + int(result["output_tokens"])
        )
    if "total_cost" not in result and all(
        key in result for key in ("input_cost", "output_cost")
    ):
        result["total_cost"] = (
            float(result["input_cost"]) + float(result["output_cost"])
        )
    return result

import time

class HealthcareImplementation:
    @property
    def last_usage(self):
        return dict(_request_usage.get() or {})

    @property
    def last_timings(self):
        return dict(_request_timings.get() or {})
    
    async def process_question(self, question: str, session_id: str) -> dict:
        request_started = time.perf_counter()
        capture = LLMUsageCapture()
        timings = {}
        _request_usage.set({})
        _request_timings.set({})
        retrieval_started = time.perf_counter()
        timings["retrieval_seconds"] = time.perf_counter() - retrieval_started
        prompt_started = time.perf_counter()
        timings["prompt_build_seconds"] = time.perf_counter() - prompt_started
        llm_started = time.perf_counter()
        logger.info(f"Processing Question | Session={session_id}")
        history = chat_memory.get_history(session_id)
        chat_memory.add_user_message(session_id=session_id, message=question)

        # Use the existing healthcare prompt template (previously unused).
        prompt_value = healthcare_prompt.invoke({"question": question})
        prompt_text = prompt_value.to_string()
        answer = await healthcare_agent.ask(prompt_text)
        timings["llm_seconds"] = time.perf_counter() - llm_started
        _request_usage.set(_normalise_usage(capture.data))

        chat_memory.add_assistant_message(session_id=session_id, message=answer)
        return {
            "answer": answer,
            "follow_up_questions": [
                "Would you like more details?",
                "Do you have additional symptoms?",
            ],
            "confidence_score": 0.95,
            "metadata": {
                "session_id": session_id,
                "history_count": len(history) + 2,
                "llm_usage": healthcare_agent.last_usage,
            },
        }
