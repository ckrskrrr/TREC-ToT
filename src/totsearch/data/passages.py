"""Offline step 2: slim corpus -> overlapping passages (+ per-doc metadata).

- Sentence-aware windows: ~`target` words; the next window starts ~`stride`
  words later (stride == target means no overlap). Never splits mid-sentence,
  except a single run-on "sentence" longer than 2x target (lists, tables).
- lead, plot and fallback are chunked separately (no passage mixes them).
- target=0 means whole-document mode: one unit per page (experiment 1).

Files written to config.DATA_DIR:
    passages_<tag>.jsonl   {"pid", "doc_id", "part", "text"}; pid = line number
    pid2doc_<tag>.npy      int64 doc_id per pid (for passage -> movie aggregation)
    doc_meta.json          doc_id -> {title, year, countries, kind, wikidata_id}
The dense model's input adds a "Title (Year): " prefix at encode time (see embed_text).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .. import config
from .slim_corpus import iter_slim

_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_ABBREV = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Prof|Gen|Capt|Lt|Col|Sgt|vs|No|Vol|Mt|Ft)|\b[A-Z])\.$")
_TITLE_SUFFIX = re.compile(r"\s*\((?:[^)]*\b(?:film|series|TV|miniseries|serial|show|programme|program|anime)\b[^)]*)\)$", re.I)


def split_sentences(text: str) -> list[str]:
    """Regex splitter: paragraphs, then sentence ends; re-joins common abbreviations."""
    out: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        pieces = _SENT_END.split(para)
        buf = ""
        for p in pieces:
            buf = f"{buf} {p}" if buf else p
            if not _ABBREV.search(buf):
                out.append(buf)
                buf = ""
        if buf:
            out.append(buf)
    return out


def _hard_split(sentence: str, target: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i:i + target]) for i in range(0, len(words), target)]


def make_windows(sentences: list[str], target: int, stride: int) -> list[str]:
    """Group sentences into ~target-word windows whose starts are ~stride words apart."""
    sents: list[str] = []
    for s in sentences:
        sents.extend(_hard_split(s, target) if len(s.split()) > 2 * target else [s])
    lens = [len(s.split()) for s in sents]
    windows, i, n = [], 0, len(sents)
    while i < n:
        j, w = i, 0
        while j < n and (w == 0 or w + lens[j] <= target * 1.25):
            w += lens[j]
            j += 1
            if w >= target:
                break
        windows.append(" ".join(sents[i:j]))
        if j >= n:
            break
        k, adv = i, 0
        while k < j and adv < stride:
            adv += lens[k]
            k += 1
        i = max(k, i + 1)
    return windows


def page_units(page: dict) -> list[tuple[str, str]]:
    """(part, text) pieces of a page, in order."""
    units = [("lead", page["lead"])]
    units.append(("plot", page["plot"]) if page["plot"] else ("fallback", page["fallback"]))
    return [(p, t) for p, t in units if t and t.strip()]


def page_passages(page: dict, target: int, stride: int) -> list[tuple[str, str]]:
    if target == 0:  # whole-document mode
        text = "\n".join(t for _, t in page_units(page))
        return [("doc", text)] if text else [("doc", page["title"])]
    out = []
    for part, text in page_units(page):
        out.extend((part, w) for w in make_windows(split_sentences(text), target, stride))
    return out or [("lead", page["title"])]  # never leave a page unsearchable


def display_title(title: str) -> str:
    """'The Dove (1927 film)' -> 'The Dove'."""
    return _TITLE_SUFFIX.sub("", title).strip()


def embed_text(text: str, meta: dict) -> str:
    year = f" ({meta['year']})" if meta.get("year") else ""
    return f"{display_title(meta['title'])}{year}: {text}"


def tag_for(target: int, stride: int) -> str:
    return "doc" if target == 0 else f"{target}_{stride}"


def passages_path(tag: str) -> Path:
    return config.DATA_DIR / f"passages_{tag}.jsonl"


def pid2doc_path(tag: str) -> Path:
    return config.DATA_DIR / f"pid2doc_{tag}.npy"


DOC_META = config.DATA_DIR / "doc_meta.json"


def build_passages(target: int, stride: int, slim_path: Path = config.SLIM_CORPUS) -> dict:
    tag = tag_for(target, stride)
    pid2doc: list[int] = []
    meta: dict[str, dict] = {}
    lengths: list[int] = []
    with open(passages_path(tag), "w", encoding="utf-8") as f:
        for page in iter_slim(slim_path):
            meta[page["doc_id"]] = {k: page[k] for k in ("title", "year", "countries", "kind", "wikidata_id")}
            for part, text in page_passages(page, target, stride):
                pid = len(pid2doc)
                f.write(json.dumps({"pid": pid, "doc_id": page["doc_id"], "part": part, "text": text},
                                   ensure_ascii=False) + "\n")
                pid2doc.append(int(page["doc_id"]))
                lengths.append(len(text.split()))
    np.save(pid2doc_path(tag), np.asarray(pid2doc, dtype=np.int64))
    if not DOC_META.exists():
        DOC_META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    ls = np.asarray(lengths)
    return {"tag": tag, "passages": len(pid2doc), "docs": len(meta),
            "words_median": int(np.median(ls)), "words_p90": int(np.percentile(ls, 90)),
            "words_max": int(ls.max())}


def load_passage_texts(tag: str) -> list[str]:
    with open(passages_path(tag), encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def load_doc_meta() -> dict[str, dict]:
    return json.loads(DOC_META.read_text(encoding="utf-8"))
