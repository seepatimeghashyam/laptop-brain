"""Retrieval gold set is scored on its own, without any model answer."""

from pathlib import Path

import docs
import evals.run_evals as E

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "friday" / "evals" / "sample_docs"
CASES = ROOT / "friday" / "evals" / "docs_cases.jsonl"


def _extractor(path):
    return [(1, path.read_text(encoding="utf-8"))], ""


def test_retrieval_gold_set_scores_without_a_model(tmp_path):
    conn = docs.connect(tmp_path / "docs.db")
    docs.reindex(conn, SAMPLE, _extractor, exts={".txt"})

    results = E.run_retrieval(conn, E.load_cases(CASES))

    assert len(results) == 3
    assert all(r["passed"] for r in results), results


def test_retrieval_reports_a_bad_gold_set(tmp_path):
    conn = docs.connect(tmp_path / "docs.db")
    docs.reindex(conn, SAMPLE, _extractor, exts={".txt"})

    results = E.run_retrieval(conn, [
        {"id": "wrong", "query": "value a function approaches",
         "expect_path_contains": "photosynthesis.txt"},
    ])

    assert results[0]["passed"] is False
    assert "does not match" in results[0]["detail"]
