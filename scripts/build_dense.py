"""Offline step 4: encode one passage set with a bge model.
    python scripts/build_dense.py --tag 150_75 [--model BAAI/bge-small-en-v1.5]
GPU strongly recommended. Resumes from checkpoints if interrupted."""
import argparse
import json
import time

from totsearch import config
from totsearch.data.passages import embed_text, load_doc_meta, passages_path
from totsearch.index.dense import DenseIndex


def model_slug(name: str) -> str:
    return name.split("/")[-1].replace("-en-v1.5", "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=f"{config.PASSAGE_WORDS}_{config.PASSAGE_STRIDE}")
    ap.add_argument("--model", default=config.EMBED_MODEL)
    ap.add_argument("--batch", type=int, default=config.EMBED_BATCH_SIZE)
    a = ap.parse_args()
    meta = load_doc_meta()
    texts = []
    with open(passages_path(a.tag), encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            texts.append(embed_text(p["text"], meta[p["doc_id"]]))
    t = time.time()
    out = config.DENSE_DIR / f"{model_slug(a.model)}_{a.tag}"
    DenseIndex(a.model, config.EMBED_QUERY_PREFIX).build(texts, out, batch_size=a.batch)
    print(f"{a.tag} / {a.model}: {len(texts):,} vectors in {time.time() - t:.0f}s -> {out}")
