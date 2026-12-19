"""First-stage retrievers that return ranked movies: BM25, dense, and hybrid.

Each retriever fetches `depth` passages (default 5,000) so that, after
grouping passages into movies, at least ~1,000 distinct movies remain for
Success@1000. Indexes are loaded once and cached.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import config
from ..data.passages import pid2doc_path
from ..index.bm25 import BM25Index
from ..index.dense import DenseIndex
from .aggregate import to_movies
from .fusion import rrf, weighted

PASSAGE_DEPTH = 5000


@lru_cache(maxsize=None)
def bm25_index(tag: str) -> BM25Index:
    k1, b = config.BM25_PARAMS["doc" if tag == "doc" else "passage"]
    return BM25Index.load(config.BM25_DIR / tag, k1, b)


@lru_cache(maxsize=None)
def dense_index(name: str) -> DenseIndex:
    """name = '<model slug>_<tag>', e.g. 'bge-small_150_75'."""
    return DenseIndex.load(config.DENSE_DIR / name)


@lru_cache(maxsize=None)
def pid2doc(tag: str) -> np.ndarray:
    return np.load(pid2doc_path(tag))


def _movies(pids, scores, tag, method, k):
    return [(h.doc_id, h.score) for h in to_movies(np.asarray(pids), np.asarray(scores), pid2doc(tag), method, k)]


# Per-query results are cached so experiments that only change fusion or
# aggregation don't search again. Cache keys include the BM25 parameters.
@lru_cache(maxsize=20000)
def _bm25_cached(tag: str, k1: float, b: float, query: str, depth: int):
    return bm25_index(tag).search(query, depth)


def bm25_passages(tag: str, query: str, depth: int = PASSAGE_DEPTH):
    idx = bm25_index(tag)
    return _bm25_cached(tag, idx.k1, idx.b, query, depth)


@lru_cache(maxsize=20000)
def dense_passages(name: str, query: str, depth: int = PASSAGE_DEPTH):
    return dense_index(name).search(query, depth)


def bm25_retriever(tag: str, method: str = "maxp", k: int = config.FINAL_K, depth: int = PASSAGE_DEPTH):
    return lambda q: _movies(*bm25_passages(tag, q, depth), tag, method, k)


def dense_retriever(name: str, tag: str, method: str = "maxp", k: int = config.FINAL_K,
                    depth: int = PASSAGE_DEPTH):
    return lambda q: _movies(*dense_passages(name, q, depth), tag, method, k)


def hybrid_retriever(dense_name: str, tag: str, fusion: str = "rrf", method: str = "maxp",
                     weight_bm25: float = 0.5, rrf_k: int = config.RRF_K, k: int = config.FINAL_K,
                     depth: int = PASSAGE_DEPTH):
    def retrieve(q):
        b = bm25_passages(tag, q, depth)
        d = dense_passages(dense_name, q, depth)
        if fusion == "rrf":
            pids, scores = rrf([b[0], d[0]], k=rrf_k)
        else:
            pids, scores = weighted([b, d], [weight_bm25, 1 - weight_bm25])
        return _movies(pids, scores, tag, method, k)
    return retrieve


def movie_rrf_retriever(retrievers: list, rrf_k: int = config.RRF_K, k: int = config.FINAL_K):
    """Fuse movie rankings (not passages) with RRF, e.g. whole-page BM25 + passage dense."""
    def retrieve(q):
        scores: dict[str, float] = {}
        for r in retrievers:
            for rank, (doc, _) in enumerate(r(q), 1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
    return retrieve
