"""LangGraph wiring for the deep-scan agent.

    ensure_pdf ─┬─(no PDF)──────────────────────────────────► persist
                └─► extract_text ─┬─(no text)──────────────► persist
                                  └─► extract_figures ► compose_report ► persist

Separate from the graph agent on purpose: a scan is keyed on a paper rather than
a chat, takes its own per-paper lock, and must not block a graph build.
"""

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.scan.nodes.compose import compose_report
from app.scan.nodes.figures import extract_figures
from app.scan.nodes.pdf import ensure_pdf
from app.scan.nodes.persist import persist
from app.scan.nodes.text import extract_text
from app.scan.state import ScanState


def _route(state: ScanState, next_node: str) -> str:
    return "persist" if state.error else next_node


def _build() -> StateGraph:
    graph = StateGraph(ScanState)

    graph.add_node("ensure_pdf", ensure_pdf)
    graph.add_node("extract_text", extract_text)
    graph.add_node("extract_figures", extract_figures)
    graph.add_node("compose_report", compose_report)
    graph.add_node("persist", persist)

    graph.add_edge(START, "ensure_pdf")
    # Both failures are recorded rather than raised: a report row with
    # status="error" is what tells the UI why the button did nothing.
    graph.add_conditional_edges(
        "ensure_pdf",
        lambda state: _route(state, "extract_text"),
        {"extract_text": "extract_text", "persist": "persist"},
    )
    graph.add_conditional_edges(
        "extract_text",
        lambda state: _route(state, "extract_figures"),
        {"extract_figures": "extract_figures", "persist": "persist"},
    )
    graph.add_edge("extract_figures", "compose_report")
    graph.add_edge("compose_report", "persist")
    graph.add_edge("persist", END)

    return graph


@lru_cache
def get_scanner():
    """Compiled scan graph (cached — compilation is not per-request work)."""
    return _build().compile()
