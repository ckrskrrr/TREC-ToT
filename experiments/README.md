# Experiments

Rule: tune on **train**; run **dev** once per final configuration. Results go to `results/<name>.csv`.
Run with `python scripts/run_experiment.py <name> --split train|dev` (retrieval) or
`python scripts/run_llm_experiments.py tune|dev` (LLM stages).

| # | Name | What changes | Needs | Status |
|---|---|---|---|---|
| 1 | `doc_vs_passage` | whole-doc vs. passage index, for BM25 / dense / hybrid | doc-level BM25 + dense indexes | done (train) |
| 2 | `passage_size` | 100 / 150 / 250 words × 0% / 50% overlap; BM25 for all, dense for 150/75 and 250/125 | several passage files | done (train) |
| — | `dev_final` | final first-stage configs, run once on dev | — | done |
| 3 | `aggregation` | MaxP vs. sum of top 3 | — | done (train) |
| 4 | `fusion` | RRF vs. weighted fusion, plus movie-level RRF | — | done (train) |
| 5 | `llm_tune` / `llm_dev` | rewrite query mode + soft filters tuned on train; on dev: rewrite+filters, closed-book, LLM candidates, full, rerank only (`scripts/run_llm_experiments.py`). `rewrite_filters+rerank` (run 2026-12-09 after the quota reset, same single re-rank model) | LLM keys | done |
| 6 | `bm25_check` | our BM25 vs. official BM25 run (TREC-ToT/bench) | official run file | done |
| — | `bm25_tune`, `bm25_doc_tune` | k1/b grids on train | — | done |
| — | `official` | official 2023 runs scored with our metrics | — | done |
| 7 | `embed_model` | bge-small vs. bge-base | second dense index (~1 h GPU) | done (train): bge-base wins → final |

## Analyses (dev; `scripts/analyze.py`, from saved run files)
| Name | What | Status |
|---|---|---|
| `closed_book` | LLM guesses 10 titles, no retrieval (same model as the re-ranker) | done (in `llm_dev`) |
| `popularity` | MRR per TMDB popularity third, per system | done |
| `robustness` | perturb one detail in queries we answer in the top 10; no LLM vs. hard vs. soft filters | done |
| `negation` | case study on the 15 dev negation-annotated queries | done |
| `errors` | where each dev answer ends up in the full system (ranked #1 / seen by re-ranker / outside top 30 / not retrieved) | done |
| `cost` | LLM calls and tokens per role and per search | done |
| `engine` | BM25 index size, build time, query time | done |
| `demo_examples` | demo examples' rank with LLM off vs. on (needs the demo server) | done |
| `personal` | 25 queries each (never tuned on), final system only | dropped (cut order; no time) |

Official dev baselines (MRR / Success@1000): BM25 0.088 / 0.41, dense 0.074 / 0.66, GPT-4 0.218 / 0.32.
