"""Milestone 4: LLM stages (experiment 5 + closed-book baseline + LLM candidate generation).

    python scripts/run_llm_experiments.py tune            # train: rewrite query mode + soft-filter params
    python scripts/run_llm_experiments.py dev [names...]  # dev: final configurations, run once

All LLM answers are cached (C:\\trec-tot-data\\llm_cache.sqlite), so re-running is free.
Results: results/llm_tune.csv, results/llm_dev.csv; LLM usage per run: results/llm_usage.jsonl.
"""
import itertools
import json
import sys
from dataclasses import replace

from totsearch import config
from totsearch.eval.evaluate import format_row, run_split
from totsearch.llm.client import get_client
from totsearch.llm.closed_book import closed_book_ranking
from totsearch.retrieval import pipeline as P

WORKERS = 4


def log_usage(experiment, system, before):
    after = get_client().usage_summary()
    with open(config.RESULTS_DIR / "llm_usage.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"experiment": experiment, "system": system, "before": before, "after": after}) + "\n")


def run(cfg_or_fn, split, experiment, system, **kw):
    before = get_client().usage_summary()
    fn = P.retriever(cfg_or_fn) if isinstance(cfg_or_fn, P.PipelineConfig) else cfg_or_fn
    row = run_split(fn, split, experiment, system, workers=WORKERS, **kw)
    print(format_row(row), flush=True)
    log_usage(experiment, system, before)
    return row


def tune():
    """Rewrite-only settings on all train queries (cheap model, no re-rank calls)."""
    base = P.PipelineConfig()
    tag = P.DENSE_NAME.split("_")[0]  # which dense model the first stage uses
    run(base, "train", "llm_tune", f"{tag}:first_stage")
    rows = {}
    for mode in ("rewrite", "both"):
        rows[mode] = run(replace(base, use_rewrite=True, query_mode=mode), "train", "llm_tune", f"{tag}:rewrite_{mode}")
    best_mode = max(rows, key=lambda m: rows[m]["MRR"])
    for pen, tol in itertools.product((0.5, 0.7, 0.85), (2, 5)):
        cfg = replace(base, use_rewrite=True, query_mode=best_mode, use_filters=True, filter_penalty=pen, year_tol=tol)
        run(cfg, "train", "llm_tune", f"{tag}:rewrite_{best_mode}+filters_p{pen}_tol{tol}")


# Final settings chosen on train by `tune` live in retrieval/pipeline.py (shared with the demo).
TUNED = P.TUNED

DEV = {
    "rewrite_filters": P.PipelineConfig(**TUNED),
    "closed_book": lambda q: [(d, 1.0 / (i + 1)) for i, d in enumerate(closed_book_ranking(q, get_client()))],
    "llm_candidates": P.PipelineConfig(**TUNED, use_llm_candidates=True),
    "full": P.FULL,
    "rerank_only": P.PipelineConfig(use_rerank=True),
    "rewrite_filters+rerank": P.PipelineConfig(**TUNED, use_rerank=True),
}


def dev(names):
    for name in names or DEV:
        run(DEV[name], "dev", "llm_dev", name)
    print(json.dumps(get_client().usage_summary(), indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune()
    else:
        dev(sys.argv[2:])
