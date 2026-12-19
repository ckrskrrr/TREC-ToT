"""Offline step 1: python scripts/build_slim.py  (~20 min, run once)."""
from totsearch import config
from totsearch.data.slim_corpus import build_slim_corpus

if __name__ == "__main__":
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(build_slim_corpus(config.CORPUS, config.SLIM_CORPUS))
