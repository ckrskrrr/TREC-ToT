"""Combine ranked passage lists from BM25 and dense (experiment 4: RRF vs. weighted).
Both return (pids, scores) arrays, best first, ready for aggregate.to_movies."""
from __future__ import annotations

import numpy as np


def rrf(ranked_lists: list[np.ndarray], k: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Reciprocal rank fusion: score(p) = sum over lists of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for pids in ranked_lists:
        for rank, pid in enumerate(pids.tolist(), 1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return _to_arrays(scores)


def weighted(results: list[tuple[np.ndarray, np.ndarray]], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Min-max normalize each list's scores to [0, 1], then weighted sum (missing = 0)."""
    scores: dict[int, float] = {}
    for (pids, s), w in zip(results, weights):
        if len(s) == 0:
            continue
        lo, hi = float(s.min()), float(s.max())
        norm = (s - lo) / (hi - lo) if hi > lo else np.ones_like(s)
        for pid, v in zip(pids.tolist(), norm.tolist()):
            scores[pid] = scores.get(pid, 0.0) + w * v
    return _to_arrays(scores)


def _to_arrays(scores: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    pids = np.fromiter(scores.keys(), np.int64, len(scores))
    vals = np.fromiter(scores.values(), np.float64, len(scores))
    order = np.argsort(-vals, kind="stable")
    return pids[order], vals[order]
