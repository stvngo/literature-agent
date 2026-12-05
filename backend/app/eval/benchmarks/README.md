# Evaluation benchmarks

Each `<id>.json` here is the ground truth for one topic, built from a single
well-known survey's reference list in Semantic Scholar by
`scripts/build_benchmarks.py`. They are committed so an evaluation is
reproducible offline and comparable across branches.

| id | survey (arXiv) |
|---|---|
| `llm` | A Survey of Large Language Models (2303.18223) |
| `gnn` | Graph Neural Networks: A Review of Methods and Applications (1812.08434) |
| `rag` | Retrieval-Augmented Generation for Large Language Models: A Survey (2312.10997) |
| `diffusion` | Diffusion Models: A Comprehensive Survey of Methods and Applications (2209.00796) |
| `vit` | A Survey on Vision Transformer (2012.12556) |
| `federated` | Advances and Open Problems in Federated Learning (1912.04977) |
| `recsys` | Deep Learning based Recommender System: A Survey and New Perspectives (1707.07435) |
| `xai` | Explainable Artificial Intelligence (XAI): Concepts, Taxonomies, … (1910.10045) |
| `contrastive_ssl` | A Survey on Contrastive Self-supervised Learning (2011.00362) |

## File format

- `id`, `prompt` (what a user would type), `mode`
- `survey`: its S2 id, arXiv id, DOI, title and year
- `cutoff_year`: the latest year among the survey's references. Surveys are
  revised after their arXiv year, so this, not `survey.year`, bounds what the
  survey could have cited. The precision proxy only considers graph papers up
  to this year.
- `reference_ids`: every resolvable reference's S2 id
- `references`: the same list with arXiv id, DOI, title, year, citation count
  and `in_set_citations` (how many of the survey's other references cite it), so
  matching works without the network
- `canonical`: the 30 references most central to the topic, and
  `canonical_method` describing the rule. Each reference is scored by
  `in_set_citations / (citations + 1)^0.25` and must have at least
  max(3, 2% of the references) in-set citations. Entries without a year, with a
  title under two words, or with "et al" in the title are skipped: these are S2
  parsing debris that S2 has attached to a highly-cited paper.

### Why centrality, not citation count

The first version took the 30 most-cited references. That measured "did the
graph include famous papers": the RAG benchmark's canonical set was GPT-3, T5,
InstructGPT and chain-of-thought — not one retrieval paper — so a graph full of
genuine RAG work scored 0% recall. Counting how often the topic's own
literature (the survey's other references) cites a paper finds the field's
landmarks: for RAG, Dense Passage Retrieval, RAG itself, RETRO, Atlas, kNN-LM,
REPLUG and the QA benchmarks; for GNNs, GCN, ChebNet, GGNN, spectral networks
and the original GNN model. The fourth-root damping keeps universally-cited
papers (ResNet, LSTM, "Attention Is All You Need") from dominating; dividing by
the square root over-corrected and promoted obscure papers with three or four
in-set citations. `METRICS_VERSION` 2 marks runs scored this way; older runs
can be rescored with `python scripts/run_eval.py --rescore <run_id>`.

## This is a proxy, not ground truth

- **One survey's view.** A survey cites what its authors chose to cite. Relevant
  work it skipped counts against the graph in the precision proxy.
- **Biased to pre-survey work.** Nothing published after the survey can be in
  its reference list, so a graph that finds the newest work scores no better
  for it. Recall rewards finding the *established* canon.
- **General-purpose papers can still appear.** Centrality damps them but a
  paper the topic genuinely builds on (T5 and GPT-3 for RAG) can stay
  canonical; that is arguably correct, but a focused graph may miss them.
- **S2 reference lists are incomplete.** Some references don't resolve to a
  paper and are dropped.

Use the numbers to compare one pipeline version against another on the same
benchmarks, not as an absolute grade.

## Adding a topic

1. Pick a well-known survey with an arXiv id and a long reference list.
2. Add a line to `CANDIDATES` in `scripts/build_benchmarks.py`: topic id, arXiv
   id, the expected title (used to verify S2 resolved the right paper) and the
   prompt.
3. Run `python scripts/build_benchmarks.py --only <id>`. A survey whose S2
   reference list has fewer than 40 resolvable entries is dropped.
4. Commit the new JSON.

Rebuilding an existing benchmark changes citation counts (and so possibly the
canonical set), which makes old and new runs less comparable. Avoid it unless
the file is wrong, and rescore stored runs afterwards
(`python scripts/run_eval.py --rescore <run_id>`) so comparisons stay fair.
