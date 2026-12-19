"""Unit tests on tiny in-memory data."""
import math

import numpy as np

from totsearch.data.passages import make_windows, split_sentences
from totsearch.eval.metrics import evaluate
from totsearch.index.bm25 import BM25Index
from totsearch.retrieval.aggregate import to_movies
from totsearch.retrieval.fusion import rrf


def test_metrics_match_ir_measures():
    import ir_measures
    from ir_measures import RR, Success

    qrels = {"q1": {"d3"}, "q2": {"d9"}, "q3": {"d1"}}
    run = {"q1": ["d1", "d2", "d3"], "q2": ["d4", "d5"], "q3": ["d1"]}
    ours = evaluate(run, qrels, ks=(1, 10))
    ir_qrels = [ir_measures.Qrel(q, d, 1) for q, ds in qrels.items() for d in ds]
    ir_run = [ir_measures.ScoredDoc(q, d, float(-i)) for q, ds in run.items() for i, d in enumerate(ds)]
    ref = ir_measures.calc_aggregate([RR, Success @ 1, Success @ 10], ir_qrels, ir_run)
    assert math.isclose(ours["MRR"], ref[RR], abs_tol=1e-9)
    assert math.isclose(ours["S@1"], ref[Success @ 1], abs_tol=1e-9)
    assert math.isclose(ours["S@10"], ref[Success @ 10], abs_tol=1e-9)


def test_bm25_matches_hand_computation():
    docs = ["apple banana apple", "banana cherry", "cherry cherry cherry date"]
    idx = BM25Index(k1=1.2, b=0.75).build(docs, workers=1)
    # tokens after stemming: apple, banana, cherri, date ; lengths 3, 2, 4 ; avg 3
    n, avg, k1, b = 3, 3.0, 1.2, 0.75

    def w(tf, df, dl):
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg))

    scores = idx.score_all("apple cherry")
    assert math.isclose(scores[0], w(2, 1, 3), rel_tol=1e-5)
    assert math.isclose(scores[1], w(1, 2, 2), rel_tol=1e-5)
    assert math.isclose(scores[2], w(3, 2, 4), rel_tol=1e-5)
    top, _ = idx.search("apple cherry", 2)
    assert top[0] == 0 or top[0] == 2


def test_windows_overlap_and_keep_sentences():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))
    sents = split_sentences(text)
    assert len(sents) == 60
    wins = make_windows(sents, 150, 75)
    assert all(w.endswith(".") for w in wins)  # never cut mid-sentence
    assert 4 <= len(wins) <= 7  # ~420 words, ~75-word stride
    assert len(make_windows(sents, 150, 150)) == 3  # no overlap


def test_aggregation_and_rrf():
    pid2doc = np.array([10, 10, 10, 20, 30])
    pids = np.array([0, 1, 2, 3, 4])
    scores = np.array([1.0, 0.9, 0.8, 1.5, 0.1])
    maxp = to_movies(pids, scores, pid2doc, "maxp")
    assert [h.doc_id for h in maxp] == ["20", "10", "30"] and maxp[1].best_pid == 0
    top3 = to_movies(pids, scores, pid2doc, "sum_top3")
    assert top3[0].doc_id == "10" and math.isclose(top3[0].score, 2.7)
    fused, _ = rrf([np.array([1, 2, 3]), np.array([3, 1])])
    assert fused[0] == 1 and fused[1] == 3
