"""SQLite FTS5 document brain for FRIDAY.

Standalone by design: this module never imports FRIDAY. The caller supplies an
extractor callback with the shape ``extractor(path) -> ([(page, text)], error)``
and chooses where the database lives (``.jarvis/docs.db`` in production, a temp
path in tests). Retrieval results carry their source path and page so callers
can cite them, and callers treat the text as untrusted data.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    path UNINDEXED,
    page UNINDEXED,
    text,
    tokenize='porter unicode61'
);
"""


def connect(db_path):
    """Open (and initialise) the index. Creates parent directories."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def chunk_text(text, size=1200, overlap=150):
    """Split text into overlapping, whitespace-normalised chunks."""
    text = " ".join((text or "").split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _iter_files(target, exts):
    target = Path(target)
    if target.is_file():
        if target.suffix.lower() in exts:
            yield target
        return
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def reindex(conn, target, extractor, exts, force=False):
    """Index new/changed files under target. Returns indexed/skipped/errors lists."""
    exts = {str(e).lower() for e in (exts or [])}
    indexed, skipped, errors = [], [], []
    for path in _iter_files(target, exts):
        key = str(path)
        try:
            stat = path.stat()
        except OSError as exc:
            errors.append((key, str(exc)))
            continue
        row = conn.execute("SELECT mtime, size FROM files WHERE path=?", (key,)).fetchone()
        if (not force and row is not None and row["size"] == stat.st_size
                and abs(row["mtime"] - stat.st_mtime) < 1.0):
            skipped.append(key)
            continue
        pages, err = extractor(path)
        if err:
            errors.append((key, err))
            continue
        conn.execute("DELETE FROM chunks WHERE path=?", (key,))
        for page_no, text in pages or []:
            for piece in chunk_text(text):
                conn.execute(
                    "INSERT INTO chunks(path, page, text) VALUES (?,?,?)",
                    (key, int(page_no or 1), piece))
        conn.execute(
            "INSERT INTO files(path, mtime, size) VALUES (?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size",
            (key, stat.st_mtime, stat.st_size))
        indexed.append(key)
    conn.commit()
    return {"indexed": indexed, "skipped": skipped, "errors": errors}


def _fts_query(query):
    """Quote each meaningful word and OR them so punctuation cannot break FTS5."""
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", query or "") if len(w) > 1]
    if not words:
        return ""
    return " OR ".join(f'"{w}"' for w in words)


def search(conn, query, k=6):
    match = _fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        "SELECT path, page, text, bm25(chunks) AS score "
        "FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?",
        (match, int(k))).fetchall()
    return [{"path": r["path"], "page": r["page"], "text": r["text"],
             "score": r["score"]} for r in rows]


def format_context(rows, budget=3000):
    """Format hits as citable blocks, capped by a character budget."""
    if not rows:
        return ""
    blocks, used = [], 0
    for row in rows:
        block = f"[source: {row['path']} p{row['page']}]\n{row['text']}"
        if used + len(block) > budget:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


def stats(conn):
    files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    return {"files": files, "chunks": chunks}
