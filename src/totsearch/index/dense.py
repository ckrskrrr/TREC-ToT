"""Dense passage index: bge embeddings + exact (flat) inner-product search.

- Passages are encoded as "Title (Year): text" (passages.embed_text), fp16 on
  the GPU, L2-normalized, so inner product = cosine similarity.
- Queries get config.EMBED_QUERY_PREFIX and truncate at 512 tokens
  (only 5 of 300 queries are longer).
- Encoding saves a checkpoint every `chunk` passages, so a crash resumes.
- Vectors are saved as plain .npy (we write the files ourselves, which avoids
  FAISS path problems on Windows); the flat FAISS index is rebuilt on load in
  about a second.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def load_model(model_name: str):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()
    model.max_seq_length = 512
    return model


class DenseIndex:
    def __init__(self, model_name: str, query_prefix: str = ""):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.model = None
        self.vectors: np.ndarray | None = None
        self.index = None
        self._lock = threading.Lock()  # one GPU encode at a time when queries run in threads

    def _ensure_model(self):
        if self.model is None:
            self.model = load_model(self.model_name)
        return self.model

    # ------------------------------------------------------------ build
    def build(self, texts: Sequence[str], directory: Path, batch_size: int = 256,
              chunk: int = 50000) -> "DenseIndex":
        directory.mkdir(parents=True, exist_ok=True)
        model = self._ensure_model()
        parts = []
        t0 = time.time()
        for c, start in enumerate(range(0, len(texts), chunk)):
            part = directory / f"part_{c:04d}.npy"
            if not part.exists():
                vec = model.encode(list(texts[start:start + chunk]), batch_size=batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False).astype(np.float16)
                np.save(part, vec)
            parts.append(part)
            done = min(start + chunk, len(texts))
            rate = done / max(time.time() - t0, 1e-6)
            print(f"  encoded {done:,}/{len(texts):,} ({rate:.0f}/s)", flush=True)
        self.vectors = np.concatenate([np.load(p) for p in parts])
        np.save(directory / "vectors.npy", self.vectors)
        for p in parts:
            p.unlink()
        (directory / "info.json").write_text(json.dumps(
            {"model": self.model_name, "query_prefix": self.query_prefix, "rows": len(self.vectors)}))
        self._build_faiss()
        return self

    def _build_faiss(self):
        import faiss

        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        for i in range(0, len(self.vectors), 100_000):  # chunked: avoids a full float32 copy (RAM peak)
            self.index.add(self.vectors[i:i + 100_000].astype(np.float32))

    # ------------------------------------------------------------ search
    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        with self._lock:
            model = self._ensure_model()
            return model.encode([self.query_prefix + q for q in queries], batch_size=32,
                                normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False).astype(np.float32)

    def search_vectors(self, qvecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, ids = self.index.search(qvecs, k)
        return ids, scores

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(row_ids, scores) of the top-k rows, best first."""
        ids, scores = self.search_vectors(self.encode_queries([query]), k)
        return ids[0], scores[0]

    # ------------------------------------------------------------ io
    @classmethod
    def load(cls, directory: Path) -> "DenseIndex":
        info = json.loads((directory / "info.json").read_text())
        idx = cls(info["model"], info.get("query_prefix", ""))
        idx.vectors = np.load(directory / "vectors.npy")
        idx._build_faiss()
        return idx
