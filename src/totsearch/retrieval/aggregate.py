"""Passage scores -> movie ranking (experiment 3: MaxP vs. sum of top 3).

Each movie keeps its best-scoring passage: it is shown in the UI and sent to
the LLM re-ranker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MovieHit:
    doc_id: str
    score: float
    best_pid: int


def to_movies(pids: np.ndarray, scores: np.ndarray, pid2doc: np.ndarray, method: str = "maxp",
              k: int | None = None) -> list[MovieHit]:
    """method: 'maxp' (max passage score) or 'sum_top3' (sum of a movie's 3 best passages)."""
    if len(pids) == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    pids, scores = pids[order], scores[order]
    docs = pid2doc[pids]
    # first occurrence of each doc in score order = its best passage
    uniq, first = np.unique(docs, return_index=True)
    best_pid = pids[first]
    if method == "maxp":
        agg = scores[first]
    elif method == "sum_top3":
        # rank of each passage within its doc (0 = best), then sum ranks 0..2
        by_doc = np.lexsort((-scores, docs))
        d_sorted = docs[by_doc]
        start = np.r_[0, np.flatnonzero(d_sorted[1:] != d_sorted[:-1]) + 1]
        rank = np.arange(len(d_sorted)) - np.repeat(start, np.diff(np.r_[start, len(d_sorted)]))
        keep = rank < 3
        agg = np.zeros(len(uniq), np.float64)
        np.add.at(agg, np.searchsorted(uniq, d_sorted[keep]), scores[by_doc][keep])
    else:
        raise ValueError(method)
    top = np.argsort(-agg, kind="stable")[: k or len(agg)]
    return [MovieHit(str(uniq[i]), float(agg[i]), int(best_pid[i])) for i in top]
