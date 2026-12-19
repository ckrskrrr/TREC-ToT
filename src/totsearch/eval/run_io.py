"""Read/write standard TREC run files: `qid Q0 doc_id rank score tag`."""
from __future__ import annotations

from pathlib import Path

from .metrics import Run


def write_run(run: dict[str, list[tuple[str, float]]], path: Path, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, ranked in run.items():
            for rank, (doc, score) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {doc} {rank} {score:.6f} {tag}\n")


def read_run(path: Path) -> Run:
    """Ranks are re-derived from scores (official files start ranks at 0; ties keep file order)."""
    rows: dict[str, list[tuple[float, int, str]]] = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.split()
            if len(parts) < 6:
                continue
            rows.setdefault(parts[0], []).append((-float(parts[4]), i, parts[2]))
    return {q: [d for _, _, d in sorted(r)] for q, r in rows.items()}
