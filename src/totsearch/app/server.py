"""FastAPI app for the live demo (deliberately minimal: the backend is the project).

    GET  /             -> static/index.html
    POST /api/search   {"query": str, "use_llm": bool}
                       -> top 10 movies (title, year, country, passage, poster, Wikipedia link)
                          + the LLM rewrite and per-stage timings
Run: python scripts/serve.py  ->  http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import config
from ..data.passage_store import passage_store
from ..data.queries import load_qrels, load_queries
from ..data.passages import display_title
from ..retrieval import pipeline as P
from . import tmdb

STATIC = Path(__file__).parent / "static"
TOP = 10
# Same settings as the evaluated systems (scripts/run_llm_experiments.py).
NO_LLM = P.PipelineConfig()
WITH_LLM = P.FULL
# Demo queries, one per robustness theme: (theme, label, source, dev query id). The page has no buttons:
# queries are pasted by hand, and when the text matches one of these the page marks its known answer.
# source "dev" = the query verbatim from the dev set; "perturbed" = the same query with one detail changed
# by the false-memory test (results/robustness_queries.jsonl). All are ranked #1 by the full system and
# their LLM answers are cached, so they are instant and use no API quota.
EXAMPLES = [
    ("Obscure movie", "monster in a cul-de-sac", "dev", "895"),          # Salvage: LLM alone never guessed it
    ("Wrong year", "human vs. aliens martial arts", "dev", "153"),     # Arena (1989): user says mid-90s
    ("Negation", "no fish, piranha or shark", "dev", "868"),           # Creepshow 2
    ("Changed detail", "Dracula, decade changed", "perturbed", "568"),  # '80s -> '90s on purpose
]


class SearchRequest(BaseModel):
    query: str
    use_llm: bool = True


def create_app(llm_config: P.PipelineConfig | None = None) -> FastAPI:
    app = FastAPI(title="Tip-of-the-Tongue Movie Search")
    with_llm = llm_config or WITH_LLM

    @app.on_event("startup")
    def warm_up():  # load indexes in the background so the first search is fast
        threading.Thread(target=lambda: P.search("a man wakes up on a train", NO_LLM), daemon=True).start()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/examples")
    def examples():
        """Example queries with their known answer (dev qrels), so the page can mark it in the results."""
        dev = {q.qid: q.text for q in load_queries("dev")}
        qrels = load_qrels("dev")
        perturbed = {}
        path = config.RESULTS_DIR / "robustness_queries.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                perturbed[row["qid"]] = row
        meta = P.doc_meta()
        out = []
        for theme, label, source, qid in EXAMPLES:
            if source == "dev" and qid in dev:
                text, note = dev[qid], ""
            elif source == "perturbed" and qid in perturbed:
                text, note = perturbed[qid]["perturbed"], f"changed on purpose: {perturbed[qid]['changed']}"
            else:
                continue
            gold = next(iter(qrels.get(qid, [])), None)
            m = meta.get(gold, {})
            out.append({"theme": theme, "label": label, "text": text, "note": note, "answer_id": gold,
                        "answer": f"{display_title(m.get('title', ''))} ({m.get('year')})" if gold else ""})
        return out

    @app.post("/api/search")
    def search(req: SearchRequest):
        q = req.query.strip()
        if not q:
            return {"results": [], "info": {}}
        cfg = replace(with_llm if req.use_llm else NO_LLM, k=TOP)
        ranked, info = P.search(q, cfg)
        meta = P.doc_meta()
        store = passage_store(P.PASSAGE_TAG)
        results = []
        for rank, (doc_id, score) in enumerate(ranked[:TOP], 1):
            m = meta.get(doc_id, {})
            pid = P.best_passage(doc_id, q)
            t = tmdb.lookup(m.get("wikidata_id")) or {}
            results.append({
                "rank": rank, "doc_id": doc_id, "title": display_title(m.get("title", doc_id)),
                "year": m.get("year"), "countries": m.get("countries", [])[:2], "kind": m.get("kind"),
                "passage": store.text(pid) if pid >= 0 else "", "poster": t.get("poster_url"),
                "wikipedia": f"https://en.wikipedia.org/?curid={doc_id}",
                "llm_guess": doc_id in info.llm_guesses,
            })
        rw = info.rewrite
        return {"results": results, "info": {
            "rewrite": None if not rw else {"query": rw.query, "year_range": rw.year_range,
                                            "countries": rw.countries, "exclusions": rw.exclusions, "kind": rw.kind},
            "ms": {k: round(v) for k, v in info.ms.items()},
        }}

    return app
