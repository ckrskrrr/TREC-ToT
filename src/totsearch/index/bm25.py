"""Self-built inverted index with BM25 scoring (no Lucene/Pyserini).

Storage (for ~1.5M passages / ~100M postings):
- vocab: list of terms; term_id = position
- postings: term-major CSR matrix (terms x rows) of raw term frequencies,
  i.e. row t lists the passages containing term t and how often
- row_len: tokens per passage
BM25 weights are computed from the raw counts when the index is loaded (or
k1/b change), so tuning k1/b on train never needs a rebuild.

Scoring (Lucene's BM25 variant):
    idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
    w(t, p)  = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(p) / avg_len))
    score(p) = sum over query tokens t of w(t, p)   (repeated query terms count again)

Building is parallel: worker processes tokenize chunks and return small local
matrices, which are merged into one global vocabulary.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .tokenizer import tokenize


def _count_chunk(texts: Sequence[str]):
    """Worker: tokenize a chunk -> (local vocab, passage-major CSR parts, lengths)."""
    vocab: dict[str, int] = {}
    indptr, indices, data, lengths = [0], [], [], []
    for text in texts:
        toks = tokenize(text)
        lengths.append(len(toks))
        for term, tf in Counter(toks).items():
            tid = vocab.get(term)
            if tid is None:
                tid = vocab[term] = len(vocab)
            indices.append(tid)
            data.append(tf)
        indptr.append(len(indices))
    return (list(vocab), np.asarray(indptr, np.int64), np.asarray(indices, np.int32),
            np.asarray(data, np.uint16), np.asarray(lengths, np.int32))


class BM25Index:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        self.vocab: list[str] = []
        self.term_id: dict[str, int] = {}
        self.tf: sp.csr_matrix | None = None  # terms x rows, raw counts
        self.row_len: np.ndarray | None = None
        self.weights: sp.csr_matrix | None = None

    # ------------------------------------------------------------ build
    def build(self, texts: Sequence[str], workers: int = 10, chunk: int = 20000) -> "BM25Index":
        chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
        term_id: dict[str, int] = {}
        indptrs, indices, datas, lens = [], [], [], []
        offset = 0
        with mp.Pool(workers) as pool:
            for local_vocab, ip, idx, dat, ln in pool.imap(_count_chunk, chunks):
                remap = np.empty(len(local_vocab), np.int32)
                for i, term in enumerate(local_vocab):
                    tid = term_id.get(term)
                    if tid is None:
                        tid = term_id[term] = len(term_id)
                    remap[i] = tid
                indptrs.append(ip[1:] + offset)
                offset += len(idx)
                indices.append(remap[idx])
                datas.append(dat)
                lens.append(ln)
        n_rows = sum(len(l) for l in lens)
        indptr = np.concatenate([np.zeros(1, np.int64)] + indptrs)
        rows_by_terms = sp.csr_matrix((np.concatenate(datas), np.concatenate(indices), indptr),
                                      shape=(n_rows, len(term_id)))
        self.tf = rows_by_terms.T.tocsr()  # term-major
        self.tf.sort_indices()
        self.vocab = [None] * len(term_id)
        for term, tid in term_id.items():
            self.vocab[tid] = term
        self.term_id = term_id
        self.row_len = np.concatenate(lens)
        self._compute_weights()
        return self

    def _compute_weights(self) -> None:
        tf = self.tf
        n_rows = len(self.row_len)
        df = np.diff(tf.indptr).astype(np.float64)
        idf = np.log1p((n_rows - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg = float(self.row_len.mean())
        norm = (self.k1 * (1 - self.b + self.b * self.row_len / avg)).astype(np.float32)
        t = tf.data.astype(np.float32)
        term_of_nnz = np.repeat(np.arange(tf.shape[0], dtype=np.int32), np.diff(tf.indptr))
        w = idf[term_of_nnz] * t * (self.k1 + 1) / (t + norm[tf.indices])
        self.weights = sp.csr_matrix((w.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)

    def set_params(self, k1: float, b: float) -> None:
        self.k1, self.b = k1, b
        self._compute_weights()

    # ------------------------------------------------------------ search
    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.row_len), np.float32)
        W = self.weights
        for term, qtf in Counter(tokenize(query)).items():
            tid = self.term_id.get(term)
            if tid is None:
                continue
            s, e = W.indptr[tid], W.indptr[tid + 1]
            scores[W.indices[s:e]] += qtf * W.data[s:e]
        return scores

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(row_ids, scores) of the top-k rows, best first."""
        scores = self.score_all(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return top, scores[top]

    # ------------------------------------------------------------ io
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "tf.npz", self.tf, compressed=False)
        np.save(directory / "row_len.npy", self.row_len)
        (directory / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, k1: float = 0.9, b: float = 0.4) -> "BM25Index":
        idx = cls(k1, b)
        idx.tf = sp.load_npz(directory / "tf.npz").tocsr()
        idx.row_len = np.load(directory / "row_len.npy")
        idx.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        idx.term_id = {t: i for i, t in enumerate(idx.vocab)}
        idx._compute_weights()
        return idx
