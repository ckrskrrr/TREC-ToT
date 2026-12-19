"""The full online pipeline. Every stage has a switch, so each experiment and the
web demo are just different PipelineConfigs.

    query -> [LLM rewrite] -> whole-page BM25 + passage dense (on the original
          and/or rewritten query) -> movie-level RRF -> [soft filters]
          -> [+ LLM title guesses that exist in our index] -> [LLM re-rank top N]
          -> ranked movies, each with its best-matching passage

The LLM never adds a movie that isn't in our index: its guesses only count when
they match a corpus page, and the re-ranker only re-orders candidates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import config
from ..data.passage_store import passage_store
from ..data.passages import load_doc_meta
from ..llm.client import get_client
from ..llm.closed_book import closed_book_ranking
from ..llm.rerank import Candidate, rerank
from ..llm.rewrite import Rewrite, rewrite_query
from . import first_stage as fs
from .filters import apply_soft_filters

DENSE_NAME = config.FINAL_DENSE  # bge-base after experiment 7
PASSAGE_TAG = f"{config.PASSAGE_WORDS}_{config.PASSAGE_STRIDE}"


@dataclass(frozen=True)
class PipelineConfig:
    use_rewrite: bool = False
    query_mode: str = "orig"          # which text the retrievers see: "orig" | "rewrite" | "both"
    use_filters: bool = False
    filter_penalty: float = 0.7
    year_tol: int = 3
    use_llm_candidates: bool = False  # add closed-book guesses that match corpus pages
    use_rerank: bool = False
    rerank_top_n: int = config.RERANK_TOP_N
    k: int = config.FINAL_K


# Tuned on train (results/llm_tune.csv, bge-base): retrieve with original + rewritten query,
# soft-filter penalty 0.5, year tolerance 2: best S@10 / S@30 (the re-ranker sees the top 30).
TUNED = dict(use_rewrite=True, query_mode="both", use_filters=True, filter_penalty=0.5, year_tol=2)
FULL = PipelineConfig(**TUNED, use_llm_candidates=True, use_rerank=True)


@dataclass
class SearchInfo:
    rewrite: Rewrite | None = None
    llm_guesses: list[str] = field(default_factory=list)
    rerank_ok: bool | None = None
    ms: dict[str, float] = field(default_factory=dict)


@lru_cache(maxsize=1)
def doc_meta() -> dict[str, dict]:
    return load_doc_meta()


@lru_cache(maxsize=4096)
def _rewrite_cached(text: str) -> Rewrite:
    return rewrite_query(text, get_client())


@lru_cache(maxsize=4096)
def _guesses_cached(text: str) -> tuple[str, ...]:
    return tuple(closed_book_ranking(text, get_client()))


@lru_cache(maxsize=4096)
def _qvec(text: str) -> np.ndarray:
    return fs.dense_index(DENSE_NAME).encode_queries([text])[0]


def first_stage(texts: list[str], k: int) -> list[tuple[str, float]]:
    rets = []
    for t in texts:
        rets += [fs.bm25_retriever("doc"), fs.dense_retriever(DENSE_NAME, PASSAGE_TAG)]
    inputs = [t for t in texts for _ in range(2)]
    scores: dict[str, float] = {}
    for r, t in zip(rets, inputs):
        for rank, (doc, _) in enumerate(r(t), 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (config.RRF_K + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:k]


def best_passage(doc_id: str, query: str) -> int:
    """pid of the movie's passage most similar (dense) to the query."""
    pids = passage_store(PASSAGE_TAG).pids_of(doc_id)
    if len(pids) == 0:
        return -1
    vecs = fs.dense_index(DENSE_NAME).vectors[pids.start:pids.stop].astype(np.float32)
    return pids.start + int(np.argmax(vecs @ _qvec(query)))


def make_candidate(doc_id: str, query: str) -> Candidate:
    store = passage_store(PASSAGE_TAG)
    m = doc_meta().get(doc_id, {})
    pids = store.pids_of(doc_id)
    intro = store.text(pids.start) if len(pids) else ""
    bp = best_passage(doc_id, query)
    return Candidate(doc_id, m.get("title", doc_id), m.get("year"), m.get("countries") or [],
                     m.get("kind", ""), intro, store.text(bp) if bp >= 0 else "")


def search(query: str, cfg: PipelineConfig) -> tuple[list[tuple[str, float]], SearchInfo]:
    info = SearchInfo()
    t0 = time.perf_counter()
    rw = None
    if cfg.use_rewrite or cfg.use_filters or cfg.query_mode != "orig":
        rw = _rewrite_cached(query)
        info.rewrite = rw
        info.ms["rewrite"] = (time.perf_counter() - t0) * 1000
    texts = {"orig": [query], "rewrite": [rw.query if rw else query],
             "both": [query] + ([rw.query] if rw and rw.ok else [])}[cfg.query_mode]
    t1 = time.perf_counter()
    ranked = first_stage(texts, max(cfg.k, 1000))
    info.ms["retrieval"] = (time.perf_counter() - t1) * 1000
    if cfg.use_filters and rw:
        ranked = apply_soft_filters(ranked, doc_meta(), rw, cfg.filter_penalty, cfg.year_tol)
    if cfg.use_llm_candidates:
        t2 = time.perf_counter()
        guesses = list(_guesses_cached(query))
        info.llm_guesses = guesses
        info.ms["llm_candidates"] = (time.perf_counter() - t2) * 1000
        scores = {d: 0.0 for d, _ in ranked}
        for rank, (d, _) in enumerate(ranked, 1):
            scores[d] += 1.0 / (config.RRF_K + rank)
        for rank, d in enumerate(guesses, 1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (config.RRF_K + rank)
        ranked = sorted(scores.items(), key=lambda x: -x[1])
    if cfg.use_rerank:
        t3 = time.perf_counter()
        top = [d for d, _ in ranked[:cfg.rerank_top_n]]
        new_order, info.rerank_ok = rerank(query, [make_candidate(d, query) for d in top], get_client())
        rest = ranked[cfg.rerank_top_n:]
        ranked = [(d, 1000.0 - i) for i, d in enumerate(new_order)] + rest
        info.ms["rerank"] = (time.perf_counter() - t3) * 1000
    info.ms["total"] = (time.perf_counter() - t0) * 1000
    return ranked[:cfg.k], info


def retriever(cfg: PipelineConfig):
    """Adapter for eval.evaluate.run_split: query text -> ranked (doc_id, score)."""
    return lambda q: search(q, cfg)[0]
