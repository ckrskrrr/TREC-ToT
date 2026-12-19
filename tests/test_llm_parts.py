"""Unit tests for the LLM-stage helpers (no network: a fake client returns canned text)."""
from totsearch.llm.client import parse_json
from totsearch.llm.closed_book import normalize_title
from totsearch.llm.rerank import Candidate, rerank
from totsearch.llm.rewrite import Rewrite
from totsearch.retrieval.filters import apply_soft_filters, filter_penalties


class FakeClient:
    def __init__(self, text):
        self.text = text

    def complete_json(self, prompt, *, role, max_tokens=0):
        return parse_json(self.text)


def cands(n):
    return [Candidate(str(i), f"T{i}", 2000, [], "film", "intro", "passage") for i in range(n)]


def test_parse_json_handles_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here is the JSON requested:\n{"ranking": [2, 1]}') == {"ranking": [2, 1]}
    assert parse_json("not json") is None


def test_rerank_repairs_bad_output():
    order, ok = rerank("q", cands(4), FakeClient('{"ranking": [3, 3, 9, "x", 1]}'))
    assert order == ["2", "0", "1", "3"]  # dupes/unknowns dropped, missing appended in original order
    order, ok = rerank("q", cands(3), FakeClient("garbage"))
    assert order == ["0", "1", "2"] and not ok


def test_soft_filters_never_remove():
    rw = Rewrite(query="q", year_range=(2000, 2004), countries=["South Korea"])
    meta = {"a": {"year": 1994, "countries": ["Taiwan"]}, "b": {"year": 2002, "countries": ["South Korea"]},
            "c": {"year": None, "countries": []}}
    assert filter_penalties(meta["a"], rw, year_tol=3) == 2
    assert filter_penalties(meta["c"], rw, year_tol=3) == 0  # unknowns are not penalized
    out = apply_soft_filters([("a", 1.0), ("b", 0.6), ("c", 0.5)], meta, rw, penalty=0.7, year_tol=3)
    assert [d for d, _ in out] == ["b", "c", "a"] and len(out) == 3


def test_title_normalization():
    assert normalize_title("The Dove (1927 film)") == normalize_title("Dove")
    assert normalize_title("Amélie") == "amelie"
    assert normalize_title("Fast & Furious") == "fast and furious"
