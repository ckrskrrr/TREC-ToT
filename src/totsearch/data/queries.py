"""Load ToT queries and qrels for a split (train, dev, or the personal test set).

qrel format: `qid 0 doc_id 1`, exactly one relevant page per query.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .. import config


@dataclass
class Query:
    qid: str
    text: str
    title: str = ""
    imdb_url: str | None = None
    wikidata_id: str | None = None
    negation_sentences: list[str] = field(default_factory=list)  # for the negation case study


def _query_path(split: str):
    return config.PERSONAL_DIR / "queries.jsonl" if split == "personal" else config.queries_path(split)


def _qrel_path(split: str):
    return config.PERSONAL_DIR / "qrel.txt" if split == "personal" else config.qrels_path(split)


def load_queries(split: str) -> list[Query]:
    out = []
    with open(_query_path(split), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            neg = [s["text"] for s in d.get("sentence_annotations") or []
                   if ((s.get("labels") or {}).get("movie") or {}).get("negation")]
            out.append(Query(qid=str(d["id"]), text=d["text"], title=d.get("title", ""),
                             imdb_url=d.get("imdb_url"), wikidata_id=d.get("wikidata_id"),
                             negation_sentences=neg))
    return out


def load_qrels(split: str) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with open(_qrel_path(split), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                qrels.setdefault(parts[0], set()).add(parts[2])
    return qrels
