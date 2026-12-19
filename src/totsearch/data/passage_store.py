"""Random access to passage text by pid without loading every passage into memory.

Builds (once) a byte-offset index for passages_<tag>.jsonl, then seeks to the line.
Also knows each document's passage range (passages of a page are contiguous).
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache

import numpy as np

from .. import config
from .passages import passages_path, pid2doc_path


class PassageStore:
    def __init__(self, tag: str):
        self.path = passages_path(tag)
        off_path = config.DATA_DIR / f"offsets_{tag}.npy"
        if not off_path.exists():
            offsets, pos = [], 0
            with open(self.path, "rb") as f:
                for line in f:
                    offsets.append(pos)
                    pos += len(line)
            np.save(off_path, np.asarray(offsets, np.int64))
        self.offsets = np.load(off_path)
        pid2doc = np.load(pid2doc_path(tag))
        change = np.flatnonzero(np.r_[True, pid2doc[1:] != pid2doc[:-1]])
        ends = np.r_[change[1:], len(pid2doc)]
        self.doc_range = {str(pid2doc[s]): (int(s), int(e)) for s, e in zip(change, ends)}
        self.f = open(self.path, "rb")
        self.lock = threading.Lock()

    def get(self, pid: int) -> dict:
        with self.lock:  # seek + read must not interleave across threads
            self.f.seek(int(self.offsets[pid]))
            line = self.f.readline()
        return json.loads(line)

    def text(self, pid: int) -> str:
        return self.get(pid)["text"]

    def pids_of(self, doc_id: str) -> range:
        s, e = self.doc_range.get(str(doc_id), (0, 0))
        return range(s, e)


@lru_cache(maxsize=None)
def passage_store(tag: str) -> PassageStore:
    return PassageStore(tag)
