"""Soft filters from the LLM rewrite: year range, country, film/TV.

A mismatch multiplies a movie's score by `penalty` (per failed filter); nothing
is ever removed, because users misremember (dev q152: "early 2000s, Korean or
Chinese" -> the 1994 Taiwanese film Vive L'Amour). The year range is widened by
`year_tol` years on each side. Movies with unknown year/country are not
penalized. Exclusions ("not animated") are left to the re-ranker, which reads
the full description.
"""
from __future__ import annotations

from ..llm.rewrite import Rewrite


def filter_penalties(meta: dict, rw: Rewrite, year_tol: int) -> int:
    """Number of soft filters this movie fails."""
    fails = 0
    if rw.year_range and meta.get("year"):
        lo, hi = rw.year_range
        if not (lo - year_tol <= meta["year"] <= hi + year_tol):
            fails += 1
    if rw.countries and meta.get("countries"):
        want = {c.lower() for c in rw.countries}
        if not any(c.lower() in want for c in meta["countries"]):
            fails += 1
    if rw.kind and meta.get("kind") in ("film", "tv") and meta["kind"] != rw.kind:
        fails += 1
    return fails


def apply_soft_filters(ranked: list[tuple[str, float]], doc_meta: dict[str, dict], rw: Rewrite,
                       penalty: float, year_tol: int) -> list[tuple[str, float]]:
    if penalty >= 1.0:
        return ranked
    out = [(d, s * penalty ** filter_penalties(doc_meta.get(d, {}), rw, year_tol)) for d, s in ranked]
    return sorted(out, key=lambda x: -x[1])
