"""False-memory robustness test (scripts/analyze.py robustness).

1. Take dev queries that rewrite + soft filters answers in its top 10.
2. An LLM changes exactly ONE concrete detail into something plausible but wrong
   (time period, country/language, or a character/plot detail), keeping the rest
   verbatim. Perturbed queries are saved to results/robustness_queries.jsonl.
3. Compare hybrid search (no LLM), rewrite + hard filters (any mismatch drops the
   movie) and rewrite + soft filters (ours) on the original vs. perturbed queries.
   Hard and soft filters use the same cached rewrites, so only the filter differs.
(The re-rank/closed-book model's free daily quota was used up by the main dev runs,
so this test only calls the rewrite model.)
"""
from __future__ import annotations

from ..llm.client import LLMClient

PROMPT = """Below is a description someone wrote of a movie they half-remember. Rewrite it so that exactly ONE
concrete detail is misremembered: change it to something plausible but wrong. Prefer the time period or
release decade, the country or language, or a detail about a main character (age, job, gender, appearance).
Keep every other word as it is. Return only JSON: {"perturbed": "<full rewritten description>",
"changed": "<old detail> -> <new detail>"}

Description:
<<QUERY>>"""


def select_queries(run: dict[str, list[str]], qrels: dict[str, set[str]], max_rank: int = 10) -> list[str]:
    return [q for q, ranked in run.items() if any(d in qrels.get(q, set()) for d in ranked[:max_rank])]


def perturb(query_text: str, client: LLMClient) -> tuple[str, str] | None:
    data = client.complete_json(PROMPT.replace("<<QUERY>>", query_text), role="perturb", max_tokens=2048)
    if not isinstance(data, dict) or not str(data.get("perturbed") or "").strip():
        return None
    new = str(data["perturbed"]).strip()
    return (new, str(data.get("changed", ""))) if new != query_text.strip() else None
