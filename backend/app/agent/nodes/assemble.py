"""Assemble and persist the graph version.

`depth` is computed here rather than left to the force simulation: it is the
longest path from the root over the DAG, which is what places foundational work
at the top and narrow recent work deeper down.
"""

import logging

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.agent.state import AgentState
from app.db import get_db
from app.models.schemas import ChangeType, GraphEdge, GraphStats, GraphVersion, PaperNode
from app.services import graph_store

logger = logging.getLogger(__name__)

CHANGE_TYPE: dict[str, ChangeType] = {
    "build": "initial",
    "expand": "expand",
    "partial_update": "partial_update",
    "rebuild": "rebuild",
}


def compute_depths(
    nodes: list[PaperNode], edges: list[GraphEdge], root_id: str | None
) -> None:
    """Longest-path layering from the root; mutates node.depth in place."""
    if not nodes:
        return

    outgoing: dict[str, list[str]] = {}
    indegree: dict[str, int] = {n.id: 0 for n in nodes}
    ids = {n.id for n in nodes}
    for edge in edges:
        if edge.source in ids and edge.target in ids:
            outgoing.setdefault(edge.source, []).append(edge.target)
            indegree[edge.target] = indegree.get(edge.target, 0) + 1

    depth = {n.id: 0 for n in nodes}
    # Kahn's algorithm; the graph is already acyclic after break_cycles().
    queue = [n.id for n in nodes if indegree.get(n.id, 0) == 0]
    if root_id and root_id in ids:
        queue = [root_id] + [q for q in queue if q != root_id]

    processed = 0
    while queue:
        current = queue.pop(0)
        processed += 1
        for target in outgoing.get(current, []):
            depth[target] = max(depth[target], depth[current] + 1)
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)

    if processed < len(nodes):
        # Defensive: any residual cycle falls back to publication order.
        years = sorted({n.year or 9999 for n in nodes})
        rank = {year: i for i, year in enumerate(years)}
        for node in nodes:
            depth.setdefault(node.id, rank.get(node.year or 9999, 0))

    for node in nodes:
        node.depth = depth.get(node.id, 0)


async def assemble_graph(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    nodes = state.papers
    if not nodes:
        return {"graph_version": None}

    await reporter.stage("assembling", "Laying out the graph…")

    edges = [
        e
        for e in state.edges
        if e.source != e.target
    ]
    compute_depths(nodes, edges, state.root_id)

    db = get_db()
    version_number = await graph_store.next_version_number(db, state.chat_id)
    graph = GraphVersion(
        chat_id=state.chat_id,
        version=version_number,
        parent_version=state.existing_version,
        change_type=CHANGE_TYPE.get(state.action or "build", "initial"),
        topic=state.topic or "",
        mode=state.mode or "broad_survey",
        root_id=state.root_id,
        root_reason=state.root_reason,
        nodes=nodes,
        edges=edges,
        stats=GraphStats(
            node_count=len(nodes),
            edge_count=len(edges),
            papers_considered=state.papers_considered,
        ),
    )
    await graph_store.save_graph_version(db, graph)

    if version_number == 1 and state.topic:
        await graph_store.set_chat_title(db, state.chat_id, state.topic)

    await reporter.graph_ready(state.chat_id, version_number)
    await reporter.stage(
        "graph_saved",
        f"Graph ready — {len(nodes)} papers, {len(edges)} connections",
        count=len(nodes),
    )
    return {"graph_version": version_number}
