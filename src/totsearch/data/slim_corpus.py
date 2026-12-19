"""Offline step 1: one streaming pass over corpus.jsonl -> slim_corpus.jsonl.

Output record per page:
    doc_id, title, kind ("film" | "tv" | "other"), wikidata_id,
    year, countries, lead, plot, fallback

- plot = plot-type sections (config.PLOT_SECTIONS) joined in page order.
- fallback only for pages with no plot section: every non-lead section whose
  name doesn't contain a config.FALLBACK_DROP_KEYWORDS word, capped at
  config.FALLBACK_MAX_WORDS.
- 4 duplicate doc_ids in the corpus: keep the first occurrence.
- Streams the raw file; JSON parsing is spread over worker processes.
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
from collections.abc import Iterator
from pathlib import Path

from .. import config
from .infobox import main_params, parse_countries, parse_year

PLOT_SET = set(config.PLOT_SECTIONS)


def iter_raw_pages(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def page_kind(wikidata_classes: list) -> str:
    names = {c[1] for c in wikidata_classes or [] if len(c) > 1}
    if "film" in names:
        return "film"
    if "television program" in names or "television series" in names:
        return "tv"
    return "other"


def _cap_words(text: str, n: int) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n])


def slim_page(raw: dict) -> dict:
    sections = raw.get("sections") or {}
    lead = (sections.get("abstract") or "").strip()
    plot_parts = [v for k, v in sections.items() if k.strip().lower() in PLOT_SET and v.strip()]
    plot = "\n".join(plot_parts).strip()
    fallback = ""
    if not plot:
        others = [(k, v) for k, v in sections.items() if k != "abstract" and v.strip()]
        keep = [v for k, v in others if not any(w in k.lower() for w in config.FALLBACK_DROP_KEYWORDS)]
        if not keep:  # stub whose only extra sections are e.g. "reception": better than nothing
            keep = [v for _, v in others]
        fallback = _cap_words("\n".join(keep).strip(), config.FALLBACK_MAX_WORDS)
        if not lead and not fallback:  # no sections at all: use the start of the full text
            fallback = _cap_words(raw.get("text") or "", config.FALLBACK_MAX_WORDS)
    params = main_params(raw.get("infoboxes"))
    return {
        "doc_id": str(raw["doc_id"]),
        "title": raw.get("page_title", ""),
        "kind": page_kind(raw.get("wikidata_classes")),
        "wikidata_id": raw.get("wikidata_id"),
        "year": parse_year(params, lead),
        "countries": parse_countries(params),
        "lead": lead,
        "plot": plot,
        "fallback": fallback,
    }


def _slim_line(line: str) -> str:
    return json.dumps(slim_page(json.loads(line)), ensure_ascii=False)


def build_slim_corpus(src: Path, dst: Path, workers: int = 10) -> dict:
    """Run the full pass; return stats."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    seen: set[str] = set()
    tmp = dst.with_suffix(".tmp")
    with open(src, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout, \
            mp.Pool(workers) as pool:
        for out in pool.imap(_slim_line, fin, chunksize=64):
            rec = json.loads(out)
            stats["pages_read"] += 1
            if rec["doc_id"] in seen:
                stats["duplicates_skipped"] += 1
                continue
            seen.add(rec["doc_id"])
            stats["pages"] += 1
            stats["kind_" + rec["kind"]] += 1
            stats["with_plot"] += bool(rec["plot"])
            stats["with_fallback"] += bool(rec["fallback"])
            stats["with_year"] += rec["year"] is not None
            stats["with_country"] += bool(rec["countries"])
            stats["empty_text"] += not (rec["lead"] or rec["plot"] or rec["fallback"])
            fout.write(out + "\n")
            if stats["pages_read"] % 25000 == 0:
                print(f"  {stats['pages_read']:,} pages", flush=True)
    tmp.replace(dst)
    return dict(stats)


def iter_slim(path: Path = config.SLIM_CORPUS) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
