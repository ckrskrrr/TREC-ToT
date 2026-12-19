"""TMDB lookups: poster + genres by Wikidata ID (for the demo) and popularity by
IMDb ID (for the popularity analysis). All responses cached in SQLite.
Free, non-commercial; the demo page credits TMDB."""
from __future__ import annotations

import json
import sqlite3
import threading

import requests

from .. import config

IMG = "https://image.tmdb.org/t/p/w185"
_lock = threading.Lock()
_db = None


def _conn():
    global _db
    if _db is None:
        config.TMDB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _db = sqlite3.connect(str(config.TMDB_CACHE), check_same_thread=False)
        _db.execute("CREATE TABLE IF NOT EXISTS find (key TEXT PRIMARY KEY, response TEXT)")
    return _db


def find(external_id: str, source: str) -> dict | None:
    """Raw /find result for an external id (source: 'wikidata_id' or 'imdb_id'); cached."""
    if not external_id or not config.TMDB_API_KEY:
        return None
    key = f"{source}:{external_id}"
    with _lock:
        row = _conn().execute("SELECT response FROM find WHERE key=?", (key,)).fetchone()
    if row:
        return json.loads(row[0])
    try:
        r = requests.get(f"https://api.themoviedb.org/3/find/{external_id}",
                         params={"api_key": config.TMDB_API_KEY, "external_source": source}, timeout=10)
    except requests.RequestException:
        return None
    if not r.ok:
        return None
    data = r.json()
    with _lock:
        _conn().execute("INSERT OR REPLACE INTO find VALUES (?, ?)", (key, json.dumps(data)))
        _conn().commit()
    return data


def _first(data: dict | None) -> dict | None:
    if not data:
        return None
    for k in ("movie_results", "tv_results", "tv_episode_results"):
        if data.get(k):
            return data[k][0]
    return None


def lookup(wikidata_id: str) -> dict | None:
    """{poster_url, popularity} for the demo, or None."""
    hit = _first(find(wikidata_id, "wikidata_id"))
    if not hit:
        return None
    return {"poster_url": IMG + hit["poster_path"] if hit.get("poster_path") else None,
            "popularity": hit.get("popularity")}


def popularity_by_imdb(imdb_url: str) -> float | None:
    imdb_id = (imdb_url or "").rstrip("/").split("/")[-1]
    hit = _first(find(imdb_id, "imdb_id")) if imdb_id.startswith("tt") else None
    return hit.get("popularity") if hit else None
