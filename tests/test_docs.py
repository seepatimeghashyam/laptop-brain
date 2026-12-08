"""FTS5 document brain: indexing, incremental reindex, citations, untrusted retrieval."""

import docs


def _extractor(path):
    return [(1, path.read_text(encoding="utf-8"))], ""


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_reindex_and_search_returns_citable_hits(tmp_path):
    _write(tmp_path, "limits.txt",
           "A limit describes the value a function approaches.")
    _write(tmp_path, "graphs.txt",
           "A derivative measures the slope of a tangent line.")
    conn = docs.connect(tmp_path / "docs.db")

    result = docs.reindex(conn, tmp_path, _extractor, exts={".txt"})
    hits = docs.search(conn, "value a function approaches")

    assert len(result["indexed"]) == 2
    assert hits and hits[0]["path"].endswith("limits.txt")
    assert "value a function approaches" in hits[0]["text"]
    assert hits[0]["page"] == 1


def test_incremental_reindex_skips_unchanged_files(tmp_path):
    _write(tmp_path, "notes.txt",
           "The mitochondria is the powerhouse of the cell.")
    conn = docs.connect(tmp_path / "docs.db")

    first = docs.reindex(conn, tmp_path, _extractor, exts={".txt"})
    second = docs.reindex(conn, tmp_path, _extractor, exts={".txt"})

    assert len(first["indexed"]) == 1
    assert second["indexed"] == []
    assert len(second["skipped"]) == 1


def test_reindex_reindexes_a_changed_file(tmp_path):
    path = _write(tmp_path, "notes.txt", "old text")
    conn = docs.connect(tmp_path / "docs.db")
    docs.reindex(conn, tmp_path, _extractor, exts={".txt"})

    path.write_text("completely new content about photosynthesis", encoding="utf-8")
    result = docs.reindex(conn, tmp_path, _extractor, exts={".txt"})
    hits = docs.search(conn, "photosynthesis")

    assert result["indexed"]
    assert hits


def test_search_returns_nothing_for_an_empty_index(tmp_path):
    conn = docs.connect(tmp_path / "docs.db")

    assert docs.search(conn, "anything") == []
    assert docs.stats(conn) == {"files": 0, "chunks": 0}


def test_format_context_includes_source_and_page():
    rows = [{"path": "C:/notes.txt", "page": 3,
             "text": "relevant bit", "score": 1.0}]

    out = docs.format_context(rows)

    assert "[source: C:/notes.txt p3]" in out
    assert "relevant bit" in out


def test_friday_docs_lookup_reports_an_empty_index(friday):
    assert "No documents are indexed" in friday.docs_lookup("limits")


def test_friday_docs_lookup_cites_after_indexing(friday, tmp_path):
    notes = tmp_path / "limits.txt"
    notes.write_text("A limit describes the value a function approaches.",
                     encoding="utf-8")

    assert "Indexed 1 file" in friday.docs_indexing(str(notes))
    out = friday.docs_lookup("value a function approaches")

    assert "limits.txt" in out
    assert "value a function approaches" in out


def test_search_docs_tool_wraps_untrusted_and_taints(friday, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("secret project codename is bluebird", encoding="utf-8")
    friday.docs_indexing(str(notes))
    friday.state["tainted"] = False

    out = friday.call_tool("search_docs", {"query": "bluebird"})

    assert out.startswith(friday._UNTRUSTED_DOC_OPEN)
    assert out.rstrip().endswith(friday._UNTRUSTED_DOC_CLOSE)
    assert friday.state["tainted"] is True
    assert "bluebird" in out
