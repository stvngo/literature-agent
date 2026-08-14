"""ChatAnthropic factories.

claude-opus-5 rejects `temperature`/`top_p`/`top_k` with a 400 and runs adaptive
thinking by default, so the planner is constructed with only `model` and
`max_tokens` — never pass sampling parameters here.
"""

from typing import Any

from langchain_anthropic import ChatAnthropic

from app.config import get_settings


def _api_key() -> str:
    key = get_settings().anthropic_api_key
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example)."
        )
    return key


def planner_llm(settings: dict[str, Any] | None = None, max_tokens: int = 8000) -> ChatAnthropic:
    """High-capability model for intent, root selection and the user-facing reply."""
    model = (settings or {}).get("planner_model") or get_settings().planner_model
    return ChatAnthropic(model=model, max_tokens=max_tokens, api_key=_api_key())


def worker_llm(settings: dict[str, Any] | None = None, max_tokens: int = 2048) -> ChatAnthropic:
    """Cheap, fast model for high-volume subtasks (queries, ranking, enrichment)."""
    model = (settings or {}).get("worker_model") or get_settings().worker_model
    return ChatAnthropic(model=model, max_tokens=max_tokens, api_key=_api_key())


def report_llm(max_tokens: int = 16000) -> ChatAnthropic:
    """Deep-scan model. Separate from the planner setting because a report is a
    long, image-heavy call whose cost profile has nothing to do with the ~3 small
    planner calls in a graph build."""
    return ChatAnthropic(
        model=get_settings().report_model, max_tokens=max_tokens, api_key=_api_key()
    )
