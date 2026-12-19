"""Central settings: file paths and every tunable constant in one place.

Values marked "tune on train" are starting points; final values are chosen on
the train split and frozen before running dev.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional: read API keys from a local .env file
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("TOT_RAW_DIR", PROJECT_ROOT / "TREC-TOT"))
# Derived files live outside OneDrive on an ASCII-only path
# (several GB; FAISS on Windows can fail to write to non-ASCII paths).
DATA_DIR = Path(os.environ.get("TOT_DATA_DIR", r"C:\trec-tot-data"))

CORPUS = RAW_DIR / "corpus.jsonl"


def queries_path(split: str) -> Path:
    return RAW_DIR / split / "queries.jsonl"


def qrels_path(split: str) -> Path:
    return RAW_DIR / split / "qrel.txt"


SLIM_CORPUS = DATA_DIR / "slim_corpus.jsonl"
PASSAGES = DATA_DIR / "passages.jsonl"
BM25_DIR = DATA_DIR / "bm25"
DENSE_DIR = DATA_DIR / "dense"
LLM_CACHE = DATA_DIR / "llm_cache.sqlite"
TMDB_CACHE = DATA_DIR / "tmdb_cache.sqlite"
RUNS_DIR = DATA_DIR / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"  # small tables/plots, kept with the code
PERSONAL_DIR = PROJECT_ROOT / "personal_test_set"

# ---------------------------------------------------------------- corpus
PLOT_SECTIONS = ("plot", "synopsis", "premise", "plot summary", "summary", "story", "storyline")
# Sections dropped from the full-text fallback (pages with no plot section):
# any section whose name contains one of these words.
FALLBACK_DROP_KEYWORDS = (
    "reception", "response", "release", "box office", "accolade", "award", "nomination",
    "reference", "external link", "further reading", "see also", "home media", "rating",
    "broadcast", "note", "critic", "review", "gross", "distribution", "legacy",
)
FALLBACK_MAX_WORDS = 1500

# ---------------------------------------------------------------- passages
PASSAGE_WORDS = 150  # target window size (sentence-aware)
PASSAGE_STRIDE = 75  # 50% overlap

# ---------------------------------------------------------------- BM25
BM25_K1 = 0.9  # default before tuning
BM25_B = 0.4
# Tuned on train (results/bm25_tune.csv, results/bm25_doc_tune.csv); other passage sizes use "passage".
BM25_PARAMS = {"doc": (1.2, 0.9), "passage": (0.6, 0.8)}

# ---------------------------------------------------------------- dense
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # default for building; bge-base-en-v1.5 for experiment 7
# Dense index used by the final pipeline. Exp 7 (train): bge-base beats bge-small
# (hybrid MRR 0.107 vs 0.093, S@100 0.41 vs 0.32), so the final system uses bge-base.
FINAL_DENSE = os.environ.get("TOT_FINAL_DENSE", "bge-base_150_75")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_BATCH_SIZE = 256
EMBED_MAX_TOKENS = 512

# ---------------------------------------------------------------- retrieval
FIRST_STAGE_K = 1000  # passages from each retriever
RRF_K = 60
AGGREGATION = "maxp"  # "maxp" or "sum_top3" (experiment 3)
SOFT_FILTER_PENALTY = 0.5  # score multiplier for filter mismatches; tune on train
RERANK_TOP_N = 30
FINAL_K = 1000  # movies kept per query in run files

# ---------------------------------------------------------------- LLM
# Check the current free-tier model names before implementing.
LLM_PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")  # = gemini-3.5-flash-lite on 2026-12-08
LLM_FALLBACK_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
# Model chain per role: (provider, model, thinking level). Tried in order; each Gemini
# model has its own free quota. Free-tier facts found on 2026-12-08: gemini-2.5-* is retired
# for new keys; gemini-3-flash-preview allows only ~20 requests/day; flash-lite models allow
# hundreds. Re-rank and closed-book share one model so "retrieval + LLM" vs. "LLM alone" is fair.
# Groq is excluded from re-ranking: its 8k tokens/min limit is below one re-rank prompt.
LLM_CHAINS = {
    "rewrite": [("gemini", "gemini-3.1-flash-lite", "minimal"), ("gemini", "gemini-flash-lite-latest", None),
                ("groq", LLM_FALLBACK_MODEL, None)],
    "rerank": [("gemini", LLM_PRIMARY_MODEL, None), ("gemini", "gemini-3.1-flash-lite", "minimal")],
    "closed_book": [("gemini", LLM_PRIMARY_MODEL, None), ("gemini", "gemini-3.1-flash-lite", "minimal"),
                    ("groq", LLM_FALLBACK_MODEL, None)],
    "perturb": [("gemini", "gemini-3.1-flash-lite", "minimal"), ("groq", LLM_FALLBACK_MODEL, None)],
}
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TMDB_API_KEY = os.environ.get("TMDB_API_KEY")
CLOSED_BOOK_GUESSES = 10

# ---------------------------------------------------------------- eval
SUCCESS_KS = (1, 10, 100, 1000)
