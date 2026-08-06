#!/usr/bin/env python3
"""Seed a small real graph so the UI can be explored without an API key.

    python scripts/seed_demo_graph.py --username <name>

Pulls real metadata from Semantic Scholar for a handful of well-known papers,
builds citation/topic edges from their actual reference lists, and saves it as
version 1 of a new chat.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agent.nodes.assemble import compute_depths  # noqa: E402
from app.agent.nodes.edges import break_cycles, citation_edges, topic_edges  # noqa: E402
from app.clients import semantic_scholar as s2  # noqa: E402
from app.db import get_db  # noqa: E402
from app.models.schemas import (  # noqa: E402
    GraphStats,
    GraphVersion,
    PaperNode,
    Relevance,
)
from app.services import graph_store  # noqa: E402

TOPIC = "chain-of-thought reasoning in large language models"

SEEDS: list[tuple[str, str, list[str], str]] = [
    ("Attention Is All You Need", "foundational", ["transformer", "attention", "architecture"], "The architecture every model here is built on."),
    ("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "foundational", ["chain-of-thought", "prompting", "reasoning"], "Introduced the core idea this topic is named after."),
    ("Self-Consistency Improves Chain of Thought Reasoning in Language Models", "recent_advance", ["chain-of-thought", "sampling", "reasoning"], "Sampling many reasoning paths and voting."),
    ("Tree of Thoughts: Deliberate Problem Solving with Large Language Models", "different_method", ["chain-of-thought", "search", "reasoning"], "Generalises linear reasoning into a search tree."),
    ("ReAct: Synergizing Reasoning and Acting in Language Models", "different_method", ["reasoning", "tool-use", "agents"], "Interleaves reasoning with external actions."),
    ("Least-to-Most Prompting Enables Complex Reasoning in Large Language Models", "similar_idea", ["prompting", "decomposition", "reasoning"], "Decomposes hard problems into ordered subproblems."),
    ("Language Models are Few-Shot Learners", "foundational", ["few-shot", "scaling", "prompting"], "Established in-context learning, which prompting relies on."),
    ("Training language models to follow instructions with human feedback", "application", ["rlhf", "alignment", "instruction-following"], "Instruction tuning that made prompting reliable."),
    ("Large Language Models are Zero-Shot Reasoners", "recent_advance", ["chain-of-thought", "zero-shot", "reasoning"], "Showed a single prompt can elicit step-by-step reasoning."),
    ("Emergent Abilities of Large Language Models", "survey", ["scaling", "emergence", "reasoning"], "Frames when reasoning abilities appear with scale."),
]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default="demo")
    args = parser.parse_args()

    print(f"Resolving {len(SEEDS)} papers from Semantic Scholar…")
    matched = await asyncio.gather(*(s2.match_title(title) for title, *_ in SEEDS))

    nodes: list[PaperNode] = []
    for (title, characterization, keywords, summary), paper in zip(SEEDS, matched):
        if not paper:
            print(f"  · skipped (no match): {title[:60]}")
            continue
        authors = paper.authors[:6] + (["et al."] if len(paper.authors) > 6 else [])
        nodes.append(
            PaperNode(
                id=paper.node_id,
                title=paper.title,
                abstract=paper.abstract,
                summary=summary,
                keywords=keywords,
                authors=authors,
                year=paper.year,
                date=paper.date,
                venue=paper.venue,
                url=paper.url,
                pdf_url=paper.pdf_url,
                source="semantic_scholar",
                citation_count=paper.citation_count,
                characterization=characterization,
                relevance=Relevance(score=0.9, explanation=summary),
            )
        )
        print(f"  · {paper.title[:58]:60} {paper.year}  {paper.citation_count:>7,} cites")

    if len(nodes) < 2:
        print("Could not resolve enough papers (Semantic Scholar may be rate limiting).")
        return 1

    print("\nFetching references for citation edges…")
    references = await s2.fetch_references([n.id[3:] for n in nodes if n.id.startswith("s2:")])

    edges = citation_edges(nodes, references)
    topic, _ = topic_edges(nodes, {(e.source, e.target) for e in edges})
    edges.extend(topic)
    edges = break_cycles(nodes, edges)

    # Semantic Scholar returns "Chain of Thought Prompting…" without hyphens,
    # so normalise before matching.
    def flat(text: str) -> str:
        return text.lower().replace("-", " ")

    root = next(
        (n for n in nodes if "chain of thought prompting" in flat(n.title)), nodes[0]
    )
    compute_depths(nodes, edges, root.id)

    db = get_db()
    await graph_store.upsert_user(db, args.username)
    chat = await graph_store.create_chat(db, args.username, TOPIC)
    await graph_store.save_graph_version(
        db,
        GraphVersion(
            chat_id=chat.id,
            version=1,
            change_type="initial",
            topic=TOPIC,
            mode="broad_survey",
            root_id=root.id,
            root_reason="It introduced chain-of-thought prompting; most of this graph builds on it.",
            nodes=nodes,
            edges=edges,
            stats=GraphStats(
                node_count=len(nodes), edge_count=len(edges), papers_considered=len(SEEDS)
            ),
        ),
    )

    citations = sum(1 for e in edges if e.type == "citation")
    print(
        f"\nSeeded chat for '{args.username}': {len(nodes)} papers, {len(edges)} edges "
        f"({citations} citation links), depths 0-{max(n.depth for n in nodes)}."
    )
    print("Open http://localhost:5173 and sign in as", args.username)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
