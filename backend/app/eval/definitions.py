"""The one place every metric is described.

Served verbatim by `GET /api/eval/metrics`, so the UI's "How we measure" text
and the quality panel's explanations can never drift from what the code does.
If you change how a metric is computed, change its `how` here in the same
commit.

Percentages are stored as 0-100 (not 0-1) so stored runs read naturally.
"""

from typing import Literal

from pydantic import BaseModel

Direction = Literal["higher", "lower", "neutral"]
Group = Literal["intrinsic", "benchmark", "run"]


class MetricDef(BaseModel):
    id: str
    label: str
    group: Group
    unit: str  # "%", "count", "years", "USD", "s", "bool", "mix"
    direction: Direction
    how: str
    good: str


METRICS: list[MetricDef] = [
    # ---------------- intrinsic: any graph, no ground truth ----------------
    MetricDef(
        id="node_count",
        label="Papers",
        group="intrinsic",
        unit="count",
        direction="neutral",
        how="Number of paper nodes in the graph version.",
        good="Close to the mode's cap (50 for a broad survey, 25 for a deep dive). "
        "Well under the cap means discovery or ranking found too little.",
    ),
    MetricDef(
        id="edge_count",
        label="Connections",
        group="intrinsic",
        unit="count",
        direction="neutral",
        how="Number of edges in the graph version, of every type.",
        good="No fixed target; read it together with the edge-type mix and edge support.",
    ),
    MetricDef(
        id="edge_type_mix",
        label="Edge-type mix",
        group="intrinsic",
        unit="mix",
        direction="neutral",
        how="Count and share of edges by type: citation, topic, similarity, temporal.",
        good="Citation edges should carry most of the structure; inferred types fill gaps.",
    ),
    MetricDef(
        id="citation_edge_share",
        label="Citation-edge share",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Citation edges divided by all edges. Citation edges come from S2 reference "
        "lists, so they are evidence; the other types are inferred by heuristics or the model.",
        good="Higher is better: a graph held together by real citations is more trustworthy. "
        "Above 50% is healthy.",
    ),
    MetricDef(
        id="layout_consistency",
        label="Layout consistency",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of edges whose source sits strictly above its target: "
        "depth[source] < depth[target]. Depth is the longest path from the root, "
        "so every edge should point downwards.",
        good="100%. Anything less means an edge points sideways or upwards in the "
        "hierarchical layout; the offending edges are listed.",
    ),
    MetricDef(
        id="largest_component_share",
        label="Largest component",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Treating edges as undirected, the size of the biggest connected group of "
        "papers divided by the number of papers.",
        good="Close to 100%: one connected map rather than islands.",
    ),
    MetricDef(
        id="isolated_nodes",
        label="Isolated papers",
        group="intrinsic",
        unit="count",
        direction="lower",
        how="Papers with no edge at all.",
        good="0. An isolated paper has no stated relationship to anything else in the "
        "graph; they are listed.",
    ),
    MetricDef(
        id="inferred_edge_support",
        label="Inferred-edge support",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="For every topic, similarity and temporal edge, we check Semantic Scholar's "
        "reference lists for its two papers. The edge is supported if one paper cites "
        "the other, or both cite at least one paper in common (bibliographic coupling). "
        "Share = supported / edges where both papers' reference lists were available. "
        "Edges we could not check are counted separately, not as failures.",
        good="Higher is better. Unsupported edges are not necessarily wrong, but they "
        "rest on the model's judgement alone; they are listed.",
    ),
    MetricDef(
        id="reference_coverage",
        label="Reference coverage",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of papers for which Semantic Scholar returned a non-empty reference "
        "list. Edge support can only be checked for these papers.",
        good="Above 80% means edge support is measured on most of the graph.",
    ),
    MetricDef(
        id="abstract_coverage",
        label="Has abstract",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of papers with a non-empty abstract.",
        good="Close to 100%; summaries and ranking are only as good as the abstract.",
    ),
    MetricDef(
        id="citation_count_coverage",
        label="Has citation count",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of papers whose citation count is known.",
        good="Close to 100%; node size and root choice depend on it.",
    ),
    MetricDef(
        id="year_coverage",
        label="Has year",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of papers with a publication year.",
        good="100%; the timeline and temporal edges need it.",
    ),
    MetricDef(
        id="pdf_coverage",
        label="Has PDF",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of papers with a PDF link (needed for the deep-scan report).",
        good="Higher is better; arXiv papers always have one.",
    ),
    MetricDef(
        id="year_span",
        label="Year span",
        group="intrinsic",
        unit="years",
        direction="neutral",
        how="Latest publication year minus earliest, over papers with a year. The "
        "earliest and latest years are shown alongside.",
        good="A broad survey should reach back to the foundational work, typically "
        "10+ years for an established field.",
    ),
    MetricDef(
        id="root_citation_percentile",
        label="Root citation percentile",
        group="intrinsic",
        unit="%",
        direction="higher",
        how="Share of the other papers in the graph that have fewer citations than the "
        "root (the suggested starting paper). Unknown counts are treated as 0.",
        good="High (80%+) for a broad survey, where the start should be a landmark "
        "paper. A deep dive may deliberately start from a less-cited paper.",
    ),
    MetricDef(
        id="root_depth",
        label="Root depth",
        group="intrinsic",
        unit="count",
        direction="lower",
        how="The layout depth of the root node.",
        good="0: the starting paper should be at the top of the layout.",
    ),
    # ---------------- benchmark: graph vs a survey's references ----------------
    MetricDef(
        id="canonical_recall",
        label="Canonical recall",
        group="benchmark",
        unit="%",
        direction="higher",
        how="The benchmark's canonical set is the 30 references most central to the "
        "topic: each of the survey's references is scored by how many of its other "
        "references cite it, damped by the fourth root of its total citation count so "
        "papers famous across all of ML (ResNet, Transformers) don't crowd out the "
        "topic's own landmarks. Recall = canonical papers found in the graph / 30. "
        "Papers are matched by S2 id, then arXiv id, then DOI, then normalised title.",
        good="Higher is better. A 50-node graph that finds half of a field's 30 "
        "landmark papers is doing well; the survey's own view is a proxy, not truth.",
    ),
    MetricDef(
        id="citation_weighted_recall",
        label="Centrality-weighted recall",
        group="benchmark",
        unit="%",
        direction="higher",
        how="Like canonical recall, but each canonical paper counts by how central it "
        "is to the topic: the number of the survey's other references that cite it. "
        "Sum of that count over found canonical papers / sum over all 30.",
        good="Higher is better. Higher than plain recall means the graph finds the "
        "papers the topic's literature leans on most and misses the periphery.",
    ),
    MetricDef(
        id="precision_proxy",
        label="Precision proxy",
        group="benchmark",
        unit="%",
        direction="higher",
        how="Among graph papers published no later than the survey's reference cutoff "
        "year (the latest year among its references), the share the survey cites. "
        "Later papers are excluded because the survey could not have cited them; the "
        "survey itself is excluded too.",
        good="Higher is better, but it is a lower bound: a survey cites a few hundred "
        "papers, so relevant work it skipped counts against the graph.",
    ),
    MetricDef(
        id="root_canonical",
        label="Root is canonical",
        group="benchmark",
        unit="bool",
        direction="higher",
        how="Whether the root paper is in the canonical set. Across topics it is "
        "reported as the share of topics where it is.",
        good="Yes for a broad survey: the suggested starting point should be a paper "
        "the field treats as a landmark.",
    ),
    # ---------------- run: cost of producing the graph ----------------
    MetricDef(
        id="cost_usd",
        label="Cost",
        group="run",
        unit="USD",
        direction="lower",
        how="Estimated from tokens: every model call made through LangChain is counted "
        "by a callback handler, and the web-search call (raw Anthropic SDK) is counted "
        "by wrapping the SDK's create method. Tokens are priced with an approximate "
        "list-price table, so treat this as an estimate.",
        good="Lower is better at equal quality.",
    ),
    MetricDef(
        id="duration_s",
        label="Duration",
        group="run",
        unit="s",
        direction="lower",
        how="Wall-clock time of the agent run, from invocation to the final state. "
        "Per-stage times come from timestamped progress events.",
        good="Lower is better at equal quality. A typical build takes 60-120s.",
    ),
]

METRICS_BY_ID = {m.id: m for m in METRICS}

# Bump when any metric's computation changes; cached quality results with an
# older version are recomputed.
# 2: canonical set chosen by topic centrality, not global citation count.
METRICS_VERSION = 2
