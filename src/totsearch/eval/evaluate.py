"""Run a retrieval function over a split and record a results row.

Row: experiment, system, split, MRR, Success@1/10/100/1000, ms/query.
Saves the run file to config.RUNS_DIR and appends the row to
results/<experiment>.csv.

Rule: tune on train; run dev once per final configuration.
"""
from __future__ import annotations

import csv
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from .. import config
from ..data.queries import load_qrels, load_queries
from .metrics import evaluate
from .run_io import write_run

Retriever = Callable[[str], list[tuple[str, float]]]  # query text -> ranked (doc_id, score)


def sample_queries(split: str, n: int | None):
    """All queries, or n evenly spaced ones (deterministic) for cheap LLM tuning."""
    qs = load_queries(split)
    if n and n < len(qs):
        step = len(qs) / n
        qs = [qs[int(i * step)] for i in range(n)]
    return qs


def run_split(retrieve: Retriever, split: str, experiment: str, system: str,
              k: int = config.FINAL_K, save: bool = True, sample: int | None = None,
              workers: int = 1) -> dict:
    queries = sample_queries(split, sample)
    all_qrels = load_qrels(split)
    qrels = {q.qid: all_qrels[q.qid] for q in queries}
    t0 = time.perf_counter()
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(lambda q: retrieve(q.text)[:k], queries))
    else:
        results = [retrieve(q.text)[:k] for q in queries]
    run = {q.qid: r for q, r in zip(queries, results)}
    ms = (time.perf_counter() - t0) * 1000 / len(queries)
    metrics = evaluate({q: [d for d, _ in r] for q, r in run.items()}, qrels, config.SUCCESS_KS)
    split_name = split if not sample else f"{split}{len(queries)}"
    row = {"experiment": experiment, "system": system, "split": split_name,
           **{m: round(v, 4) for m, v in metrics.items()}, "ms_per_query": round(ms, 1)}
    if save:
        safe = re.sub(r'[<>:"/\\|?*]', "_", system)  # Windows-safe file name
        write_run(run, config.RUNS_DIR / experiment / f"{safe}.{split_name}.run", tag=safe)
        append_row(experiment, row)
    return row


def append_row(experiment: str, row: dict) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{experiment}.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def format_row(row: dict) -> str:
    return (f"{row['system']:<34} {row['split']:<5} MRR {row['MRR']:.4f}  S@1 {row['S@1']:.3f}  "
            f"S@10 {row['S@10']:.3f}  S@100 {row['S@100']:.3f}  S@1000 {row['S@1000']:.3f}  "
            f"{row['ms_per_query']:.0f} ms/q")
