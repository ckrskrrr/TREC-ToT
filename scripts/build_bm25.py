"""Offline step 3: build the BM25 index for one passage set.
    python scripts/build_bm25.py --tag 150_75      (passages)
    python scripts/build_bm25.py --tag doc         (whole pages, experiment 1)
Builds passages first if the passage file doesn't exist yet."""
import argparse
import time

from totsearch import config
from totsearch.data.passages import build_passages, load_passage_texts, passages_path
from totsearch.index.bm25 import BM25Index

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=f"{config.PASSAGE_WORDS}_{config.PASSAGE_STRIDE}")
    a = ap.parse_args()
    if not passages_path(a.tag).exists():
        words, stride = (0, 0) if a.tag == "doc" else map(int, a.tag.split("_"))
        print(build_passages(words, stride))
    t = time.time()
    texts = load_passage_texts(a.tag)
    idx = BM25Index(config.BM25_K1, config.BM25_B).build(texts)
    idx.save(config.BM25_DIR / a.tag)
    print(f"{a.tag}: {len(texts):,} rows, {len(idx.vocab):,} terms, {idx.tf.nnz:,} postings, "
          f"{time.time() - t:.0f}s")
