"""LangGraph wiring for the literature-graph agent.

    analyze_intent ─┬─(chat_only / error)──────────────────────► respond
                    └─► generate_queries ► search_papers ► dedup_merge
                        ► resolve_metadata ► snowball_citations
                        ► rank_filter ► enrich_papers ► build_edges
                        ► select_root ► assemble_graph ► respond
"""

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agent.nodes.assemble import assemble_graph
from app.agent.nodes.dedup import dedup_merge
from app.agent.nodes.edges import build_edges
from app.agent.nodes.enrich import enrich_papers
from app.agent.nodes.intent import analyze_intent, route_after_intent
from app.agent.nodes.queries import generate_queries
from app.agent.nodes.rank import rank_filter
from app.agent.nodes.resolve import resolve_metadata
from app.agent.nodes.respond import respond
from app.agent.nodes.root import select_root
from app.agent.nodes.search import search_papers
from app.agent.nodes.snowball import snowball_citations
from app.agent.state import AgentState


def _build() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("analyze_intent", analyze_intent)
    graph.add_node("generate_queries", generate_queries)
    graph.add_node("search_papers", search_papers)
    graph.add_node("dedup_merge", dedup_merge)
    graph.add_node("resolve_metadata", resolve_metadata)
    graph.add_node("snowball_citations", snowball_citations)
    graph.add_node("rank_filter", rank_filter)
    graph.add_node("enrich_papers", enrich_papers)
    graph.add_node("build_edges", build_edges)
    graph.add_node("select_root", select_root)
    graph.add_node("assemble_graph", assemble_graph)
    graph.add_node("respond", respond)

    graph.add_edge(START, "analyze_intent")
    graph.add_conditional_edges(
        "analyze_intent",
        route_after_intent,
        {"generate_queries": "generate_queries", "respond": "respond"},
    )
    graph.add_edge("generate_queries", "search_papers")
    graph.add_edge("search_papers", "dedup_merge")
    graph.add_edge("dedup_merge", "resolve_metadata")
    graph.add_edge("resolve_metadata", "snowball_citations")
    graph.add_edge("snowball_citations", "rank_filter")
    graph.add_edge("rank_filter", "enrich_papers")
    graph.add_edge("enrich_papers", "build_edges")
    graph.add_edge("build_edges", "select_root")
    graph.add_edge("select_root", "assemble_graph")
    graph.add_edge("assemble_graph", "respond")
    graph.add_edge("respond", END)

    return graph


@lru_cache
def get_agent():
    """Compiled agent graph (cached — compilation is not per-request work)."""
    return _build().compile()
