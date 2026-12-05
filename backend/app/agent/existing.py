"""Which of the previous graph's papers a run carries forward.

Shared by resolve_metadata (which drops candidates already in the graph),
rank_filter (whose budget shrinks as the graph grows) and enrich_papers (which
merges the carried papers back in), so all three agree on the same set.
"""

from app.agent.state import AgentState
from app.models.schemas import PaperNode

# Refocusing drops previously-collected papers that were only weakly relevant.
PARTIAL_UPDATE_MIN_RELEVANCE = 0.4


def kept_existing_nodes(state: AgentState) -> list[PaperNode]:
    if state.action not in ("expand", "partial_update") or not state.existing_nodes:
        return []
    if state.action == "partial_update":
        return [
            n
            for n in state.existing_nodes
            if n.relevance.score >= PARTIAL_UPDATE_MIN_RELEVANCE
        ]
    return list(state.existing_nodes)


def existing_identity_keys(state: AgentState) -> set[str]:
    """Every identity key of every carried-forward node, including S2 ids
    learned for them during this run."""
    keys: set[str] = set()
    for node in kept_existing_nodes(state):
        keys.update(node.identity_keys())
        s2_id = state.existing_s2_ids.get(node.id)
        if s2_id:
            keys.add(f"s2:{s2_id}")
    return keys
