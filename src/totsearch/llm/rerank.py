"""Online step 5: listwise LLM re-rank of the top config.RERANK_TOP_N movies.

One call per query. Each candidate is shown as
    [i] Title (Year, Country, film|tv)
    Intro: first ~50 words of the Wikipedia lead
    Matched: best-matching passage (~150 words)
The LLM returns {"ranking": [...]}. Robust parsing: unknown or duplicate numbers
are dropped and any missing candidates are appended in their original order;
if parsing fails entirely, the original order is kept.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..data.passages import display_title
from .client import LLMClient

PROMPT = (Path(__file__).parent / "prompts" / "rerank.txt").read_text(encoding="utf-8")


@dataclass
class Candidate:
    doc_id: str
    title: str
    year: int | None
    countries: list[str]
    kind: str
    intro: str
    passage: str


def _words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def format_candidates(cands: list[Candidate]) -> str:
    blocks = []
    for i, c in enumerate(cands, 1):
        meta = ", ".join(x for x in [str(c.year) if c.year else "", "/".join(c.countries[:2]), c.kind] if x)
        block = f"[{i}] {display_title(c.title)} ({meta})\nIntro: {_words(c.intro, 50)}"
        if c.passage and c.passage != c.intro:
            block += f"\nMatched: {_words(c.passage, 160)}"
        blocks.append(block)
    return "\n\n".join(blocks)


def rerank(query: str, cands: list[Candidate], client: LLMClient) -> tuple[list[str], bool]:
    """Return (doc_ids in the new order, parsed_ok)."""
    if len(cands) <= 1:
        return [c.doc_id for c in cands], True
    prompt = (PROMPT.replace("<<N>>", str(len(cands))).replace("<<QUERY>>", query)
              .replace("<<CANDIDATES>>", format_candidates(cands)))
    data = client.complete_json(prompt, role="rerank", max_tokens=4096)
    ranking = data.get("ranking") if isinstance(data, dict) else data if isinstance(data, list) else None
    if not isinstance(ranking, list):
        return [c.doc_id for c in cands], False
    order, seen = [], set()
    for x in ranking:
        try:
            i = int(x) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(cands) and i not in seen:
            seen.add(i)
            order.append(i)
    order += [i for i in range(len(cands)) if i not in seen]
    return [cands[i].doc_id for i in order], len(seen) >= len(cands) // 2
