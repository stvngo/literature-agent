"""Assemble and persist the graph version.

`depth` is computed here rather than left to the force simulation: it is the
longest path to each paper from the papers with no in-graph predecessor, which
is what places foundational work at the top and narrow recent work deeper down.
The root is highlighted wherever it lands; it is not forced to the top.
"""

import logging
from collections import deque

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
    nodes: list[PaperNode], edges: list[GraphEdge], root_id: str | None = None
) -> None:
    """Longest-path layering from the sources; mutates node.depth in place.

    A node's depth is the length of the longest path reaching it from any node
    with no in-graph predecessor, so on a DAG every edge points strictly
    downwards (depth[source] < depth[target]). The root is deliberately *not*
    forced to depth 0: foundational work that precedes it stays above it, and
    the frontend highlights the root wherever it falls. `root_id` is accepted
    for caller compatibility and does not affect the layering.
    """
    if not nodes:
        return

    ids = {n.id for n in nodes}
    outgoing: dict[str, list[str]] = {}
    indegree: dict[str, int] = {n.id: 0 for n in nodes}
    seen: set[tuple[str, str]] = set()
    for edge in edges:
        pair = (edge.source, edge.target)
        if (
            edge.source == edge.target
            or edge.source not in ids
            or edge.target not in ids
            or pair in seen
        ):
            continue
        seen.add(pair)
        outgoing.setdefault(edge.source, []).append(edge.target)
        indegree[edge.target] += 1

    depth = {n.id: 0 for n in nodes}
    # Kahn's algorithm: a node is dequeued only once every predecessor has been,
    # so its depth is final by the time it relaxes its children.
    queue = deque(n.id for n in nodes if indegree[n.id] == 0)
    processed: set[str] = set()
    while queue:
        current = queue.popleft()
        processed.add(current)
        for target in outgoing.get(current, []):
            depth[target] = max(depth[target], depth[current] + 1)
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)

    if len(processed) < len(nodes):
        # Defensive: break_cycles() should leave a DAG. If a cycle survives, the
        # nodes on or behind it fall back to publication order, never placed
        # above what their already-placed predecessors imply.
        logger.warning(
            "compute_depths: %d nodes on or behind a cycle",
            len(nodes) - len(processed),
        )
        years = sorted({n.year or 9999 for n in nodes})
        rank = {year: i for i, year in enumerate(years)}
        for node in nodes:
            if node.id not in processed:
                depth[node.id] = max(depth[node.id], rank[node.year or 9999])

    for node in nodes:
        node.depth = depth[node.id]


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
