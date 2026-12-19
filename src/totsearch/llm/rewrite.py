"""Online step 1: turn a rambling ToT description into a clean query + soft-filter hints.

Output JSON (fixed schema):
    {"query": str, "year_range": [int, int] | null, "countries": [str],
     "exclusions": [str], "kind": "film" | "tv" | null}
Invalid or missing JSON -> fall back to the original text with no filters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..data.infobox import normalize_country
from .client import LLMClient

PROMPT = (Path(__file__).parent / "prompts" / "rewrite.txt").read_text(encoding="utf-8")


@dataclass
class Rewrite:
    query: str
    year_range: tuple[int, int] | None = None
    countries: list[str] = field(default_factory=list)
    exclusions: list[str] = field(default_factory=list)
    kind: str | None = None
    ok: bool = True  # False when the LLM output could not be used


def rewrite_query(text: str, client: LLMClient) -> Rewrite:
    data = client.complete_json(PROMPT.replace("<<QUERY>>", text), role="rewrite", max_tokens=1024)
    if not isinstance(data, dict) or not str(data.get("query") or "").strip():
        return Rewrite(query=text, ok=False)
    yr = data.get("year_range")
    year_range = None
    if isinstance(yr, list) and len(yr) == 2:
        try:
            lo, hi = sorted(int(y) for y in yr)
            if 1880 <= lo <= 2030 and 1880 <= hi <= 2030:
                year_range = (lo, hi)
        except (TypeError, ValueError):
            pass
    countries = [normalize_country(c) for c in data.get("countries") or [] if isinstance(c, str) and c.strip()]
    exclusions = [e.strip() for e in data.get("exclusions") or [] if isinstance(e, str) and e.strip()]
    kind = data.get("kind") if data.get("kind") in ("film", "tv") else None
    return Rewrite(query=str(data["query"]).strip(), year_range=year_range, countries=countries,
                   exclusions=exclusions, kind=kind)
