"""Pull release year and country out of raw-wikitext infobox values.

Infobox params are raw wikitext, e.g.
    released = "{{Film date|1997|01|17|df=y}}"   or "July 27, 1993"
    first_aired = "{{Start date|1997|9|8}}"
    country = "[[West Germany]]<ref>...</ref>" or "{{Plainlist|\n* United States\n* France}}"
Coverage measured: year 98% (infobox or first year in the lead), country 85%.
"""
from __future__ import annotations

import re

MAIN_INFOBOXES = ("film", "television", "animanga/video", "television film", "television episode")
YEAR_FIELDS = ("released", "release_date", "first_aired", "airdate", "year", "released_date")

_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"<[^>]+>")
_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_YEAR = re.compile(r"(?<!\d)(18[89]\d|19\d\d|20[0-2]\d)(?!\d)")
# list templates whose arguments are the actual values
_LIST_TPL = re.compile(r"\{\{\s*(?:plainlist|plain list|ubl|unbulleted list|flatlist|flat list|hlist|bulleted list)\s*\|", re.I)
_ANY_TPL = re.compile(r"\{\{[^{}]*\}\}")

COUNTRY_ALIASES = {
    "usa": "United States", "us": "United States", "u.s.": "United States", "u.s.a.": "United States",
    "united states of america": "United States", "america": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "england": "United Kingdom", "scotland": "United Kingdom",
    "wales": "United Kingdom", "great britain": "United Kingdom", "britain": "United Kingdom",
    "south korea": "South Korea", "korea": "South Korea", "republic of korea": "South Korea",
    "people's republic of china": "China", "prc": "China", "hong kong": "Hong Kong",
    "republic of china": "Taiwan", "soviet union": "Soviet Union", "ussr": "Soviet Union",
}


def _clean(value: str) -> str:
    v = _REF.sub(" ", value)
    v = _COMMENT.sub(" ", v)
    v = _TAG.sub(" ", v)
    return _LINK.sub(r"\1", v)


def strip_wikitext(value: str) -> str:
    """Remove refs, comments, HTML, links and templates; return plain text."""
    v = _clean(value)
    v = _LIST_TPL.sub("", v)
    prev = None
    while prev != v:  # innermost templates first
        prev, v = v, _ANY_TPL.sub(" ", v)
    v = v.replace("'''", "").replace("''", "").replace("}}", " ").replace("{{", " ")
    return re.sub(r"\s+", " ", v).strip()


def main_params(infoboxes: list) -> dict:
    """Params of the film/TV infobox if present, else of the first infobox."""
    boxes = [ib for ib in infoboxes or [] if isinstance(ib, dict)]
    for ib in boxes:
        if (ib.get("name") or "").strip().lower() in MAIN_INFOBOXES:
            return ib.get("params") or {}
    return (boxes[0].get("params") or {}) if boxes else {}


def parse_year(params: dict, lead: str) -> int | None:
    """Earliest plausible year from the date fields, else the first year in the lead's opening."""
    for field in YEAR_FIELDS:
        raw = params.get(field)
        if raw:
            years = [int(y) for y in _YEAR.findall(_clean(raw))]
            if years:
                return min(years)
    m = _YEAR.search(lead[:400])
    return int(m.group(1)) if m else None


def normalize_country(name: str) -> str:
    n = name.split("(")[0].strip(" .,;:-*()\"'").strip()  # "France (original footage" -> "France"
    if n.lower().startswith("the "):
        n = n[4:]
    return COUNTRY_ALIASES.get(n.lower(), n)


def parse_countries(params: dict) -> list[str]:
    """Normalized country names from the `country` param (may be several)."""
    raw = params.get("country")
    if not raw:
        return []
    v = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)  # <br> separates list items
    v = _clean(v)
    v = _LIST_TPL.sub("", v)
    v = re.sub(r"\{\{\s*flag(?:icon|country)?\s*\|([^|}]*)[^}]*\}\}", r"\1", v, flags=re.I)  # {{flag|France}}
    v = _ANY_TPL.sub(" ", v).replace("}}", " ").replace("{{", " ")
    out = []
    for part in re.split(r"[\n*|,;/]|\s{2,}", v):
        c = normalize_country(part)
        if 2 <= len(c) <= 40 and not any(ch.isdigit() for ch in c) and "=" not in c and c not in out:
            out.append(c)
    return out
