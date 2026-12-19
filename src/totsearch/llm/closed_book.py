"""Closed-book baseline: the LLM guesses titles with no retrieval.

Guesses are matched to corpus pages by normalized title (lowercase, accents and
punctuation removed, leading article and "(film)"-style suffix dropped); the
year breaks ties between pages with the same title. Unmatched guesses are
misses. The matched guesses are also reused as extra candidates for the
re-ranker (the "LLM candidate generation, verified against our index" stretch).
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from .. import config
from ..data.passages import display_title, load_doc_meta
from .client import LLMClient

PROMPT = (Path(__file__).parent / "prompts" / "closed_book.txt").read_text(encoding="utf-8")


def normalize_title(title: str) -> str:
    t = unicodedata.normalize("NFKD", display_title(title)).encode("ascii", "ignore").decode().lower()
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = re.sub(r"^(the|a|an) ", "", t.strip())
    return re.sub(r"\s+", " ", t).strip()


class TitleMatcher:
    """Normalized title -> [(doc_id, year)], built from doc_meta."""

    def __init__(self):
        self.index: dict[str, list[tuple[str, int | None]]] = {}
        for doc_id, m in load_doc_meta().items():
            self.index.setdefault(normalize_title(m["title"]), []).append((doc_id, m.get("year")))

    def match(self, title: str, year: int | None) -> str | None:
        hits = self.index.get(normalize_title(title))
        if not hits:
            return None
        if year is None or len(hits) == 1:
            return hits[0][0]
        return min(hits, key=lambda h: abs((h[1] or 9999) - year))[0]  # same title: closest year wins


@lru_cache(maxsize=1)
def title_matcher() -> TitleMatcher:
    return TitleMatcher()


def guess_titles(query: str, client: LLMClient, n: int = config.CLOSED_BOOK_GUESSES) -> list[tuple[str, int | None]]:
    data = client.complete_json(PROMPT.replace("<<N>>", str(n)).replace("<<QUERY>>", query),
                                role="closed_book", max_tokens=2048)
    guesses = data.get("guesses") if isinstance(data, dict) else data if isinstance(data, list) else []
    out = []
    for g in guesses or []:
        if isinstance(g, dict) and str(g.get("title") or "").strip():
            try:
                year = int(g.get("year")) if g.get("year") not in (None, "") else None
            except (TypeError, ValueError):
                year = None
            out.append((str(g["title"]).strip(), year))
    return out[:n]


def closed_book_ranking(query: str, client: LLMClient) -> list[str]:
    """Doc ids of matched guesses, in guess order, without duplicates."""
    m = title_matcher()
    out = []
    for title, year in guess_titles(query, client):
        d = m.match(title, year)
        if d and d not in out:
            out.append(d)
    return out
