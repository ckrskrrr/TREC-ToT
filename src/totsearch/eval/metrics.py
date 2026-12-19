"""MRR and Success@k (one relevant movie per query).
Cross-checked against ir_measures in tests/test_metrics.py.
Note: with 150 queries, one query moves MRR by up to 0.0067."""
from __future__ import annotations

Run = dict[str, list[str]]  # qid -> ranked doc_ids


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def success_at(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(d in relevant for d in ranked[:k]))


def per_query(run: Run, qrels: dict[str, set[str]]) -> dict[str, float]:
    """qid -> reciprocal rank (queries missing from the run score 0)."""
    return {q: reciprocal_rank(run.get(q, []), rel) for q, rel in qrels.items()}


def evaluate(run: Run, qrels: dict[str, set[str]], ks=(1, 10, 100, 1000)) -> dict[str, float]:
    n = len(qrels)
    out = {"MRR": sum(per_query(run, qrels).values()) / n}
    for k in ks:
        out[f"S@{k}"] = sum(success_at(run.get(q, []), rel, k) for q, rel in qrels.items()) / n
    return out
