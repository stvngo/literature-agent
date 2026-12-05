"""Token tracking must see model calls made *inside* LangGraph nodes.

Nodes call `llm.ainvoke(...)` without forwarding their config, so these tests
pin the behaviour the eval runner relies on: callbacks given to the graph in
`config["callbacks"]` reach plain calls, `with_structured_output` calls and
streaming calls alike.
"""

from types import SimpleNamespace
from typing import Any, AsyncIterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.eval.timing import TimingReporter
from app.eval.usage import UsageTracker, price_for, track_raw_sdk


class FakeClaude(BaseChatModel):
    model: str = "claude-haiku-4-5"

    @property
    def _llm_type(self) -> str:
        return "fake-claude"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = self.model
        return params

    def _usage(self):
        return {
            "input_tokens": 120,
            "output_tokens": 30,
            "total_tokens": 150,
            "input_token_details": {"cache_read": 20},
        }

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if kwargs.get("tools"):
            message = AIMessage(
                content="",
                tool_calls=[{"name": "Choice", "args": {"pick": "b"}, "id": "t1"}],
                usage_metadata=self._usage(),
                response_metadata={"model_name": self.model},
            )
        else:
            message = AIMessage(
                content="ok", usage_metadata=self._usage(), response_metadata={"model_name": self.model}
            )
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="he",
                usage_metadata={"input_tokens": 50, "output_tokens": 0, "total_tokens": 50},
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="llo",
                usage_metadata={"input_tokens": 0, "output_tokens": 9, "total_tokens": 9},
                response_metadata={"model_name": self.model},
            )
        )

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)


class Choice(BaseModel):
    pick: str


class S(BaseModel):
    out: str = ""


async def test_callbacks_reach_calls_inside_nodes():
    planner = FakeClaude(model="claude-opus-5")
    worker = FakeClaude(model="claude-haiku-4-5")

    async def plain(state: S):
        await planner.ainvoke([HumanMessage("hi")])  # no config forwarded
        return {"out": "a"}

    async def structured(state: S):
        choice = await worker.with_structured_output(Choice).ainvoke([HumanMessage("pick")])
        return {"out": choice.pick}

    async def streamed(state: S):
        text = ""
        async for chunk in planner.astream([HumanMessage("write")]):
            text += chunk.content
        return {"out": text}

    graph = StateGraph(S)
    graph.add_node("plain", plain)
    graph.add_node("structured", structured)
    graph.add_node("streamed", streamed)
    graph.add_edge(START, "plain")
    graph.add_edge("plain", "structured")
    graph.add_edge("structured", "streamed")
    graph.add_edge("streamed", END)

    tracker = UsageTracker()
    final = await graph.compile().ainvoke(S(), config={"callbacks": [tracker]})
    assert final["out"] == "hello"

    opus = tracker.by_model["claude-opus-5"]
    haiku = tracker.by_model["claude-haiku-4-5"]
    assert opus.calls == 2 and haiku.calls == 1
    assert opus.calls_without_usage == 0 and haiku.calls_without_usage == 0
    # plain: 100 uncached + 20 cache-read in, 30 out; streamed: 50 in, 9 out
    assert (opus.input_tokens, opus.cache_read_tokens, opus.output_tokens) == (150, 20, 39)
    assert (haiku.input_tokens, haiku.output_tokens) == (100, 30)

    summary = tracker.summary()
    expected_haiku = (100 * 1 + 20 * 0.1 + 30 * 5) / 1e6
    assert abs(summary["by_model"]["claude-haiku-4-5"]["cost_usd"] - round(expected_haiku, 4)) < 1e-9
    assert summary["total_usd"] > 0


def test_price_lookup_matches_dated_snapshots():
    assert price_for("claude-haiku-4-5-20251001") == (1.0, 5.0)
    assert price_for("claude-opus-5") == (5.0, 25.0)
    assert price_for("claude-opus-5-5") == (4.0, 20.0)
    assert price_for("gpt-whatever") is None


async def test_raw_sdk_web_search_is_recorded_and_restored(monkeypatch):
    from anthropic.resources.messages import AsyncMessages

    usage = SimpleNamespace(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        server_tool_use=SimpleNamespace(web_search_requests=3),
    )

    async def fake_create(self, **kwargs):
        return SimpleNamespace(model=kwargs["model"], usage=usage)

    monkeypatch.setattr(AsyncMessages, "create", fake_create)
    tracker = UsageTracker()
    client = AsyncMessages.__new__(AsyncMessages)
    with track_raw_sdk(tracker):
        await AsyncMessages.create(
            client, model="claude-haiku-4-5", tools=[{"type": "web_search_20260209", "name": "web_search"}]
        )
        # Calls without a web-search tool (LangChain's own) are not counted here.
        await AsyncMessages.create(client, model="claude-haiku-4-5", tools=[{"name": "x"}])
    assert AsyncMessages.create is fake_create
    entry = tracker.by_model["claude-haiku-4-5"]
    assert entry.calls == 1 and entry.web_searches == 3
    assert entry.sources == {"anthropic-sdk"}
    assert abs(entry.cost("claude-haiku-4-5") - (1000 * 1 + 200 * 5) / 1e6 - 0.03) < 1e-9


async def test_timing_reporter_durations():
    reporter = TimingReporter()
    await reporter.stage("a", "A")
    await reporter.stage("b", "B", count=3)
    await reporter.graph_ready("c", 1)
    stages = reporter.stages(end=reporter.events[-1]["t"] + 2.0)
    assert [s["stage"] for s in stages] == ["a", "b", "graph_ready"]
    assert stages[-1]["duration_s"] == 2.0
    assert all(s["duration_s"] >= 0 for s in stages)
    assert reporter.graph == ("c", 1)
