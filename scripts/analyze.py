"""Milestone 5 analyses on dev, computed from saved run files (no new LLM calls).

    python scripts/analyze.py popularity   # MRR / S@10 per TMDB-popularity tercile, per system
    python scripts/analyze.py negation     # the 15 dev queries with a negation-annotated sentence

Results: results/popularity.csv, results/negation.csv
"""
import csv
import sys

import numpy as np

from totsearch import config
from totsearch.app.tmdb import popularity_by_imdb
from totsearch.data.queries import load_qrels, load_queries
from totsearch.eval.metrics import per_query, success_at
from totsearch.eval.run_io import read_run

OFFICIAL = config.DATA_DIR / "official_runs_2023"
SYSTEMS = {  # label -> run file (dev)
    "Official BM25": OFFICIAL / "bm25_dev.run",
    "Official dense (fine-tuned)": OFFICIAL / "distilbert_dev.run",
    "GPT-4 alone (official)": OFFICIAL / "gpt4_dev.run",
    "Ours: BM25": config.RUNS_DIR / "dev_final" / "ours_bm25_doc.dev.run",
    "Ours: dense": config.RUNS_DIR / "dev_final" / "ours_dense_base_150.dev.run",
    "Ours: hybrid": config.RUNS_DIR / "dev_final" / "ours_final_movie_rrf(bm25_doc+dense_base_150).dev.run",
    "Ours: LLM alone (closed-book)": config.RUNS_DIR / "llm_dev" / "closed_book.dev.run",
    "Ours: full system": config.RUNS_DIR / "llm_dev" / "full.dev.run",
}


def load_systems():
    return {name: read_run(p) for name, p in SYSTEMS.items() if p.exists()}


def write_csv(name, rows):
    with open(config.RESULTS_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def popularity():
    queries = load_queries("dev")
    qrels = load_qrels("dev")
    pop = {q.qid: popularity_by_imdb(q.imdb_url) for q in queries}
    known = {q: p for q, p in pop.items() if p is not None}
    print(f"TMDB popularity found for {len(known)}/{len(pop)} dev answers")
    cuts = np.percentile(list(known.values()), [100 / 3, 200 / 3])
    bucket = {q: ("obscure" if p <= cuts[0] else "middle" if p <= cuts[1] else "famous") for q, p in known.items()}
    print(f"tercile cut points (TMDB popularity): {cuts[0]:.2f}, {cuts[1]:.2f}")
    rows = []
    for name, run in load_systems().items():
        rr = per_query(run, qrels)
        row = {"system": name}
        for b in ("famous", "middle", "obscure"):
            qs = [q for q in bucket if bucket[q] == b]
            row[f"MRR_{b}"] = round(float(np.mean([rr[q] for q in qs])), 4)
            row[f"S@10_{b}"] = round(float(np.mean([success_at(run.get(q, []), qrels[q], 10) for q in qs])), 3)
            row[f"n_{b}"] = len(qs)
        rows.append(row)
        print(f"{name:32} MRR famous {row['MRR_famous']:.3f} | middle {row['MRR_middle']:.3f} | "
              f"obscure {row['MRR_obscure']:.3f}    S@10 {row['S@10_famous']:.2f} / {row['S@10_middle']:.2f} / "
              f"{row['S@10_obscure']:.2f}")
    write_csv("popularity", rows)


def negation():
    queries = [q for q in load_queries("dev") if q.negation_sentences]
    qrels = {q.qid: load_qrels("dev")[q.qid] for q in queries}
    print(f"{len(queries)} dev queries with a negation sentence")
    rows = []
    for name, run in load_systems().items():
        rr = per_query(run, qrels)
        s10 = np.mean([success_at(run.get(q, []), qrels[q], 10) for q in qrels])
        rows.append({"system": name, "MRR": round(float(np.mean(list(rr.values()))), 4), "S@10": round(float(s10), 3),
                     "n": len(qrels)})
        print(f"{name:32} MRR {rows[-1]['MRR']:.3f}  S@10 {rows[-1]['S@10']:.2f}")
    write_csv("negation", rows)


def robustness():
    """False memory: perturb one detail in queries we answer in the top 10; soft vs. hard filters."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    from totsearch.eval.robustness import perturb, select_queries
    from totsearch.llm.client import get_client
    from totsearch.retrieval import pipeline as P

    qrels = load_qrels("dev")
    text = {q.qid: q.text for q in load_queries("dev")}
    # Selection + systems avoid the re-rank / closed-book model (its free daily quota ran out on
    # 2026-12-08): only the rewrite model is called, so every run here uses one model per role.
    soft_run = read_run(config.RUNS_DIR / "llm_dev" / "rewrite_filters.dev.run")
    qids = select_queries(soft_run, qrels)
    print(f"{len(qids)} dev queries answered in the top 10 by rewrite + soft filters")
    client = get_client()
    with ThreadPoolExecutor(4) as pool:
        perturbed = dict(zip(qids, pool.map(lambda q: perturb(text[q], client), qids)))
    perturbed = {q: p for q, p in perturbed.items() if p}
    with open(config.RESULTS_DIR / "robustness_queries.jsonl", "w", encoding="utf-8") as f:
        for q, (new, changed) in perturbed.items():
            f.write(json.dumps({"qid": q, "changed": changed, "perturbed": new}, ensure_ascii=False) + "\n")
    from dataclasses import replace
    soft = P.PipelineConfig(**P.TUNED)
    systems = {
        "Hybrid search, no LLM": lambda t: P.search(t, P.PipelineConfig())[0],
        "Rewrite + hard filters": lambda t: P.search(t, replace(soft, filter_penalty=0.0))[0],
        "Rewrite + soft filters (ours)": lambda t: P.search(t, soft)[0],
    }
    rows = []
    for name, fn in systems.items():
        with ThreadPoolExecutor(4) as pool:
            before = dict(zip(perturbed, pool.map(lambda q: [d for d, _ in fn(text[q])], perturbed)))
            after = dict(zip(perturbed, pool.map(lambda q: [d for d, _ in fn(perturbed[q][0])], perturbed)))
        sub = {q: qrels[q] for q in perturbed}
        rr_b, rr_a = per_query(before, sub), per_query(after, sub)
        s10_b = np.mean([success_at(before[q], sub[q], 10) for q in sub])
        s10_a = np.mean([success_at(after[q], sub[q], 10) for q in sub])
        rows.append({"system": name, "n": len(sub), "MRR_before": round(float(np.mean(list(rr_b.values()))), 4),
                     "MRR_after": round(float(np.mean(list(rr_a.values()))), 4),
                     "S@10_before": round(float(s10_b), 3), "S@10_after": round(float(s10_a), 3)})
        r = rows[-1]
        print(f"{name:32} MRR {r['MRR_before']:.3f} -> {r['MRR_after']:.3f}   "
              f"S@10 {r['S@10_before']:.2f} -> {r['S@10_after']:.2f}   (n={r['n']})")
    write_csv("robustness", rows)


def demo_examples():
    """Rank of the known answer for each demo example, LLM off vs. on (needs the demo server running;
    the examples' LLM answers are cached, so this makes no API calls). Writes results/demo_examples.csv."""
    import requests

    base = "http://127.0.0.1:8000"
    rows = []
    for ex in requests.get(f"{base}/api/examples", timeout=30).json():
        ranks = {}
        for use_llm in (False, True):
            d = requests.post(f"{base}/api/search", json={"query": ex["text"], "use_llm": use_llm}, timeout=900).json()
            r = next((m["rank"] for m in d["results"] if m["doc_id"] == ex["answer_id"]), None)
            ranks[use_llm] = f"#{r}" if r else ">10"
        rows.append({"theme": ex["theme"], "label": ex["label"], "answer": ex["answer"],
                     "rank_off": ranks[False], "rank_on": ranks[True], "note": ex["note"]})
        print(rows[-1])
    write_csv("demo_examples", rows)


def engine():
    """Facts about our own BM25 engine: index size, build time, query time (results/engine.csv)."""
    import statistics
    import tempfile
    import time
    from pathlib import Path

    from totsearch.data.passages import load_passage_texts
    from totsearch.index.bm25 import BM25Index

    rows = []
    for tag, label in (("doc", "whole pages"), ("150_75", "150-word passages")):
        texts = load_passage_texts(tag)
        k1, b = config.BM25_PARAMS["doc" if tag == "doc" else "passage"]
        t0 = time.perf_counter()
        idx = BM25Index(k1, b).build(texts)
        build_s = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as d:
            idx.save(Path(d))
            size_mb = sum(f.stat().st_size for f in Path(d).iterdir()) / 1e6
        qs = [q.text for q in load_queries("train")]
        times = []
        for q in qs:
            t = time.perf_counter()
            idx.search(q, 1000)
            times.append((time.perf_counter() - t) * 1000)
        rows.append({"index": label, "rows": len(texts), "terms": len(idx.vocab), "postings": idx.tf.nnz,
                     "build_seconds": round(build_s), "size_mb": round(size_mb),
                     "median_query_ms": round(statistics.median(times), 1)})
        print(rows[-1])
    write_csv("engine", rows)


def cost():
    """Average LLM calls and tokens per role (from the LLM cache), and per search for the full system."""
    import sqlite3

    db = sqlite3.connect(str(config.LLM_CACHE))
    rows = []
    for role, model in (("rewrite", "gemini-3.1-flash-lite"), ("closed_book", "gemini-flash-lite-latest"),
                        ("rerank", "gemini-flash-lite-latest")):
        n, tin, tout = db.execute("SELECT count(*), avg(in_tok), avg(out_tok) FROM cache WHERE role=? AND model=?",
                                  (role, model)).fetchone()
        rows.append({"role": role, "model": model, "calls_cached": n, "avg_input_tokens": round(tin or 0),
                     "avg_output_tokens": round(tout or 0)})
        print(f"{role:12} {model:26} {n:4} calls  input {tin:6.0f}  output {tout:5.0f} tokens/call")
    tot_in, tot_out = sum(r["avg_input_tokens"] for r in rows), sum(r["avg_output_tokens"] for r in rows)
    rows.append({"role": "full system, per search", "model": "", "calls_cached": 3, "avg_input_tokens": tot_in,
                 "avg_output_tokens": tot_out})
    print(f"full system: 3 calls, ~{tot_in} input + ~{tot_out} output tokens per search")
    write_csv("llm_cost", rows)


def errors():
    """Where each dev answer ends up in the full system (re-ranker sees the top 30 of the candidate list)."""
    qrels = load_qrels("dev")
    pre = read_run(config.RUNS_DIR / "llm_dev" / "llm_candidates.dev.run")
    full = read_run(SYSTEMS["Ours: full system"])

    def rank(run, q):
        lst = run.get(q, [])
        g = next(iter(qrels[q]))
        return lst.index(g) + 1 if g in lst else None

    counts = {"ranked #1": 0, "seen by the re-ranker (top 30), not first": 0,
              "retrieved, outside the top 30": 0, "not retrieved at all": 0}
    for q in qrels:
        rf, rp = rank(full, q), rank(pre, q)
        key = ("ranked #1" if rf == 1 else "seen by the re-ranker (top 30), not first" if rp and rp <= 30
               else "retrieved, outside the top 30" if rp else "not retrieved at all")
        counts[key] += 1
    for k, v in counts.items():
        print(f"{k:45} {v:4}  ({v / len(qrels) * 100:.0f}%)")
    write_csv("errors", [{"outcome": k, "queries": v, "share": round(v / len(qrels), 3)} for k, v in counts.items()])


if __name__ == "__main__":
    globals()[sys.argv[1]]()
