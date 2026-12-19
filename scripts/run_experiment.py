"""python scripts/run_experiment.py <name> [--split train|dev]

Experiments (see experiments/README.md):
    official        score the official 2023 baseline runs with our metrics
    bm25_check      exp 6: our whole-page BM25 vs. the official BM25 run
    bm25_tune       grid over k1, b for passage BM25 (train only)
    doc_vs_passage  exp 1: whole page vs. passages for BM25 / dense / hybrid
    passage_size    exp 2: passage size and overlap (BM25; dense for built indexes)
    aggregation     exp 3: MaxP vs. sum of top 3
    fusion          exp 4: RRF vs. weighted fusion
Rule: tune on train; dev only for final configurations and the official comparison.
"""
import argparse
import itertools

from totsearch import config
from totsearch.data.queries import load_qrels
from totsearch.eval.evaluate import append_row, format_row, run_split
from totsearch.eval.metrics import evaluate
from totsearch.eval.run_io import read_run
from totsearch.retrieval import first_stage as fs

OFFICIAL = config.DATA_DIR / "official_runs_2023"
DENSE = "bge-small"
PASSAGES = f"{config.PASSAGE_WORDS}_{config.PASSAGE_STRIDE}"


def show(row):
    print(format_row(row), flush=True)


def official(split):
    for system in ("bm25", "distilbert", "gpt4"):
        for sp in ("train", "dev"):
            m = evaluate(read_run(OFFICIAL / f"{system}_{sp}.run"), load_qrels(sp), config.SUCCESS_KS)
            row = {"experiment": "official", "system": f"official_{system}", "split": sp,
                   **{k: round(v, 4) for k, v in m.items()}, "ms_per_query": 0}
            append_row("official", row)
            show(row)


def bm25_check(split):
    idx = fs.bm25_index("doc")
    for k1, b in ((0.9, 0.4), (1.2, 0.75)):
        idx.set_params(k1, b)
        for sp in ("train", "dev"):
            show(run_split(fs.bm25_retriever("doc"), sp, "bm25_check", f"ours_doc_bm25_k1={k1}_b={b}"))


def bm25_tune(split):
    idx = fs.bm25_index(PASSAGES)
    for k1, b in itertools.product((0.6, 0.9, 1.2, 1.5), (0.2, 0.4, 0.6, 0.8)):
        idx.set_params(k1, b)
        show(run_split(fs.bm25_retriever(PASSAGES), "train", "bm25_tune", f"passage_bm25_k1={k1}_b={b}"))


def bm25_doc_tune(split):
    idx = fs.bm25_index("doc")
    for k1, b in itertools.product((0.9, 1.2, 1.5, 2.0), (0.6, 0.75, 0.9, 1.0)):
        idx.set_params(k1, b)
        show(run_split(fs.bm25_retriever("doc"), "train", "bm25_doc_tune", f"doc_bm25_k1={k1}_b={b}"))


def doc_vs_passage(split):
    for tag in ("doc", PASSAGES):
        show(run_split(fs.bm25_retriever(tag), split, "doc_vs_passage", f"bm25_{tag}"))
        name = f"{DENSE}_{tag}"
        if (config.DENSE_DIR / name / "info.json").exists():
            show(run_split(fs.dense_retriever(name, tag), split, "doc_vs_passage", f"dense_{tag}"))
            show(run_split(fs.hybrid_retriever(name, tag), split, "doc_vs_passage", f"hybrid_rrf_{tag}"))


def passage_size(split):
    for words, stride in ((100, 50), (100, 100), (150, 75), (150, 150), (250, 125), (250, 250)):
        tag = f"{words}_{stride}"
        if not (config.BM25_DIR / tag).exists():
            print(f"skip {tag}: run scripts/build_bm25.py --tag {tag}")
            continue
        show(run_split(fs.bm25_retriever(tag), split, "passage_size", f"bm25_{tag}"))
        name = f"{DENSE}_{tag}"
        if (config.DENSE_DIR / name / "info.json").exists():
            show(run_split(fs.dense_retriever(name, tag), split, "passage_size", f"dense_{tag}"))
            show(run_split(fs.hybrid_retriever(name, tag), split, "passage_size", f"hybrid_rrf_{tag}"))


def aggregation(split):
    name = f"{DENSE}_{PASSAGES}"
    for method in ("maxp", "sum_top3"):
        show(run_split(fs.bm25_retriever(PASSAGES, method), split, "aggregation", f"bm25_{method}"))
        show(run_split(fs.dense_retriever(name, PASSAGES, method), split, "aggregation", f"dense_{method}"))
        show(run_split(fs.hybrid_retriever(name, PASSAGES, method=method), split, "aggregation",
                       f"hybrid_rrf_{method}"))


def fusion(split):
    name = f"{DENSE}_{PASSAGES}"
    for rrf_k in (20, 60, 100):
        show(run_split(fs.hybrid_retriever(name, PASSAGES, "rrf", rrf_k=rrf_k), split, "fusion", f"rrf_k={rrf_k}"))
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        show(run_split(fs.hybrid_retriever(name, PASSAGES, "weighted", weight_bm25=w), split, "fusion",
                       f"weighted_bm25={w}"))
    # movie-level fusion: lets whole-page BM25 combine with passage dense
    bm25_doc = fs.bm25_retriever("doc")
    dense_p = fs.dense_retriever(name, PASSAGES)
    show(run_split(fs.movie_rrf_retriever([bm25_doc, dense_p]), split, "fusion", "movie_rrf(bm25_doc+dense_150)"))
    show(run_split(fs.movie_rrf_retriever([bm25_doc, dense_p, fs.bm25_retriever(PASSAGES)]), split, "fusion",
                   "movie_rrf(bm25_doc+dense_150+bm25_150)"))


def embed_model(split):
    """Exp 7: bge-small vs. bge-base (150/75 passages), dense alone and in the final hybrid."""
    bd = fs.bm25_retriever("doc")
    for model in ("bge-small", "bge-base"):
        name = f"{model}_{PASSAGES}"
        if not (config.DENSE_DIR / name / "info.json").exists():
            print(f"skip {name}: run scripts/build_dense.py")
            continue
        d = fs.dense_retriever(name, PASSAGES)
        show(run_split(d, split, "embed_model", f"dense_{model}"))
        show(run_split(fs.movie_rrf_retriever([bd, d]), split, "embed_model", f"hybrid_{model}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="one or more experiments (run in one process to share caches)")
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    for name in a.names:
        globals()[name](a.split)
