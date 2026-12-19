"""Popularity breakdown: does each system do worse on obscure movies?

- TMDB popularity (and vote count) for each gold movie via its imdb_url
  (TMDB /find endpoint, external_source=imdb_id). All 300 queries have one.
- Split gold movies into popularity terciles; report MRR per tercile for
  each system, including the closed-book LLM (expected to drop hardest on
  obscure movies; that's the argument for retrieval).
"""
from __future__ import annotations


def fetch_gold_popularity(split: str) -> dict[str, float]:
    """qid -> TMDB popularity (cached)."""
    raise NotImplementedError


def breakdown(per_query_rr: dict[str, dict[str, float]], popularity: dict[str, float]) -> "object":
    """system -> qid -> RR; returns a table (pandas DataFrame) of MRR per tercile."""
    raise NotImplementedError
