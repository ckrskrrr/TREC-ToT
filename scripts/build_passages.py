"""Offline step 2: python scripts/build_passages.py [--words 150 --stride 75]"""
import argparse

from totsearch import config
from totsearch.data.passages import build_passages

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=config.PASSAGE_WORDS)
    ap.add_argument("--stride", type=int, default=config.PASSAGE_STRIDE)
    a = ap.parse_args()
    out = config.DATA_DIR / f"passages_{a.words}_{a.stride}.jsonl"
    print(build_passages(config.SLIM_CORPUS, out, a.words, a.stride))
