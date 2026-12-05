"""Token accounting and an approximate cost estimate for one agent run.

Two capture paths, because the pipeline talks to Claude two ways:

- Every LangChain model call (plain `ainvoke`, `with_structured_output`, and
  `astream`) reports through `UsageTracker`, a callback handler passed in
  `config["callbacks"]`. LangGraph propagates it into nodes through a context
  variable, so nodes don't need to forward `config` to their model calls.
- The web-search call in `search.py` uses the raw `anthropic` SDK, which knows
  nothing about LangChain callbacks. `track_raw_sdk()` wraps
  `AsyncMessages.create` for the duration of a run and records only requests
  that carry a web-search server tool, so LangChain's own SDK calls (which go
  through the same method) are not double counted.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)

# USD per million tokens (input, output). Approximate list prices for the
# first-party API as of 2026-11; they are an estimate, not a bill. Matched on
# model-id prefix, longest first, so dated snapshots resolve to their family.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25
WEB_SEARCH_USD_PER_1K = 10.0
PRICE_NOTE = (
    "Approximate first-party list prices as of 2026-11 (USD per million tokens); "
    "cache reads at 0.1x and cache writes at 1.25x input; web search $10 per 1,000 "
    "searches. An estimate, not a bill."
)


def price_for(model: str) -> tuple[float, float] | None:
    for prefix in sorted(PRICE_TABLE, key=len, reverse=True):
        if model.startswith(prefix):
            return PRICE_TABLE[prefix]
    return None


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0  # uncached input only
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_searches: int = 0
    calls_without_usage: int = 0
    sources: set[str] = field(default_factory=set)

    def cost(self, model: str) -> float | None:
        price = price_for(model)
        if price is None:
            return None
        inp, out = price
        return (
            self.input_tokens * inp
            + self.cache_read_tokens * inp * CACHE_READ_MULTIPLIER
            + self.cache_write_tokens * inp * CACHE_WRITE_MULTIPLIER
            + self.output_tokens * out
        ) / 1_000_000 + self.web_searches * WEB_SEARCH_USD_PER_1K / 1000


class UsageTracker(AsyncCallbackHandler):
    """Collects per-model token usage from LangChain chat-model callbacks."""

    run_inline = True

    def __init__(self) -> None:
        self.by_model: dict[str, ModelUsage] = {}
        self._model_for_run: dict[UUID, str] = {}
        self.untracked: list[str] = []

    # -- LangChain callbacks --

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        params = kwargs.get("invocation_params") or {}
        model = (
            (metadata or {}).get("ls_model_name")
            or params.get("model")
            or params.get("model_name")
            or "unknown"
        )
        self._model_for_run[run_id] = str(model)

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        model = self._model_for_run.pop(run_id, "unknown")
        usage = _usage_from_result(response)
        message_model = _model_from_result(response)
        self._add(message_model or model, usage, source="langchain")

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        model = self._model_for_run.pop(run_id, "unknown")
        # A failed call may still have been billed for its input; we can't see it.
        entry = self.by_model.setdefault(model, ModelUsage())
        entry.calls += 1
        entry.calls_without_usage += 1
        entry.sources.add("langchain")

    # -- raw SDK --

    def record_raw(self, model: str, usage: Any) -> None:
        server = getattr(usage, "server_tool_use", None)
        self._add(
            model,
            {
                "input": getattr(usage, "input_tokens", 0) or 0,
                "output": getattr(usage, "output_tokens", 0) or 0,
                "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
                "web_searches": getattr(server, "web_search_requests", 0) or 0,
            },
            source="anthropic-sdk",
        )

    # -- reporting --

    def _add(self, model: str, usage: dict[str, int] | None, *, source: str) -> None:
        entry = self.by_model.setdefault(model, ModelUsage())
        entry.calls += 1
        entry.sources.add(source)
        if usage is None:
            entry.calls_without_usage += 1
            return
        entry.input_tokens += usage.get("input", 0)
        entry.output_tokens += usage.get("output", 0)
        entry.cache_read_tokens += usage.get("cache_read", 0)
        entry.cache_write_tokens += usage.get("cache_write", 0)
        entry.web_searches += usage.get("web_searches", 0)

    def summary(self) -> dict[str, Any]:
        by_model: dict[str, Any] = {}
        total = 0.0
        unpriced: list[str] = []
        for model, usage in sorted(self.by_model.items()):
            cost = usage.cost(model)
            if cost is None:
                unpriced.append(model)
            else:
                total += cost
            data = asdict(usage)
            data["sources"] = sorted(usage.sources)
            data["cost_usd"] = round(cost, 4) if cost is not None else None
            by_model[model] = data
        return {
            "total_usd": round(total, 4),
            "by_model": by_model,
            "unpriced_models": unpriced,
            "untracked": list(self.untracked),
            "price_note": PRICE_NOTE,
        }


def _usage_from_result(response: LLMResult) -> dict[str, int] | None:
    for generations in response.generations:
        for generation in generations:
            message = getattr(generation, "message", None)
            meta = getattr(message, "usage_metadata", None) if message is not None else None
            if meta:
                details = meta.get("input_token_details") or {}
                cache_read = details.get("cache_read") or 0
                cache_write = details.get("cache_creation") or 0
                # LangChain folds cached tokens into input_tokens; split them back out.
                uncached = max((meta.get("input_tokens") or 0) - cache_read - cache_write, 0)
                return {
                    "input": uncached,
                    "output": meta.get("output_tokens") or 0,
                    "cache_read": cache_read,
                    "cache_write": cache_write,
                }
    raw = (response.llm_output or {}).get("usage") if response.llm_output else None
    if raw:
        get = raw.get if isinstance(raw, dict) else lambda k, d=None: getattr(raw, k, d)
        return {
            "input": get("input_tokens", 0) or 0,
            "output": get("output_tokens", 0) or 0,
            "cache_read": get("cache_read_input_tokens", 0) or 0,
            "cache_write": get("cache_creation_input_tokens", 0) or 0,
        }
    return None


def _model_from_result(response: LLMResult) -> str | None:
    for generations in response.generations:
        for generation in generations:
            message = getattr(generation, "message", None)
            meta = getattr(message, "response_metadata", None) or {}
            model = meta.get("model_name") or meta.get("model")
            if model:
                return str(model)
    return None


# ---------------- raw SDK capture ----------------

_current: contextvars.ContextVar[UsageTracker | None] = contextvars.ContextVar(
    "eval_usage_tracker", default=None
)


def _is_web_search_request(kwargs: dict[str, Any]) -> bool:
    for tool in kwargs.get("tools") or []:
        kind = tool.get("type", "") if isinstance(tool, dict) else getattr(tool, "type", "")
        if str(kind).startswith("web_search"):
            return True
    return False


@contextlib.contextmanager
def track_raw_sdk(tracker: UsageTracker) -> Iterator[None]:
    """Record web-search calls made through the raw anthropic SDK during a run."""
    try:
        from anthropic.resources.messages import AsyncMessages
    except Exception as exc:  # pragma: no cover - SDK layout changed
        tracker.untracked.append(f"web search: could not wrap the anthropic SDK ({exc})")
        yield
        return

    original = AsyncMessages.create
    token = _current.set(tracker)

    @functools.wraps(original)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        response = await original(self, *args, **kwargs)
        active = _current.get()
        if active is not None and _is_web_search_request(kwargs):
            if kwargs.get("stream"):
                active.untracked.append("web search: streamed request, usage not captured")
            else:
                usage = getattr(response, "usage", None)
                model = getattr(response, "model", None) or str(kwargs.get("model", "unknown"))
                if usage is None:
                    active.untracked.append("web search: response had no usage")
                else:
                    active.record_raw(model, usage)
        return response

    AsyncMessages.create = wrapped  # type: ignore[method-assign]
    try:
        yield
    finally:
        AsyncMessages.create = original  # type: ignore[method-assign]
        _current.reset(token)
