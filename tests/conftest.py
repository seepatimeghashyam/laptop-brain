import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _sub in ("friday", "jarvis"):
    _p = ROOT / _sub
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Keep the UI import light: no Sapi5/COM init during tests.
os.environ.setdefault("FRIDAY_NO_TTS", "1")

import JARVIS  # noqa: E402


@pytest.fixture
def friday(tmp_path, monkeypatch):
    import FRIDAY as F
    data = tmp_path / ".jarvis"
    monkeypatch.setattr(F, "DATA_DIR", data)
    monkeypatch.setattr(F, "MEMORY_JSON", data / "memory.json")
    monkeypatch.setattr(F, "MEMORY_FILE", tmp_path / "memory.md")
    monkeypatch.setattr(F, "DOCS_DB", data / "docs.db")
    monkeypatch.setattr(F, "CHATS_DIR", data / "chats")
    monkeypatch.setattr(F, "STUDY_DIR", data / "study")
    monkeypatch.setattr(F, "UPLOADS_DIR", data / "uploads")
    monkeypatch.setattr(F, "BACKUP_DIR", tmp_path / ".jarvis_backups")
    F._MEM_CACHE["items"] = None
    monkeypatch.setitem(F.state, "study", None)
    monkeypatch.setitem(F.state, "study_subject", None)
    monkeypatch.setitem(F.state, "summary", "")
    monkeypatch.setitem(F.state, "prompt_tokens", 0)
    monkeypatch.setitem(F.state, "eval_tokens", 0)
    monkeypatch.setitem(F.state, "confirm", False)
    monkeypatch.setitem(F.state, "tainted", False)
    monkeypatch.setitem(F.state, "ui", False)
    F._WEB_CACHE.update(key=None, text="", at=0.0)
    return F


@pytest.fixture
def jarvis(tmp_path, monkeypatch):
    """Import JARVIS and point its working state at a throwaway project."""
    monkeypatch.setitem(JARVIS.state, "root", tmp_path)
    monkeypatch.setitem(JARVIS.state, "confirm", False)
    monkeypatch.setitem(JARVIS.state, "undo", [])
    monkeypatch.setitem(JARVIS.state, "edited", [])
    monkeypatch.setitem(JARVIS.state, "tainted", False)
    monkeypatch.setitem(JARVIS.state, "auto_commit", JARVIS.AUTO_COMMIT)
    monkeypatch.setitem(JARVIS.state, "dirty_before", set())
    monkeypatch.setitem(JARVIS.state, "test_on", True)
    monkeypatch.setattr(JARVIS, "MEMORY_FILE", tmp_path / "memory.md")
    monkeypatch.setattr(JARVIS, "LOG_FILE", tmp_path / "jarvis_log.txt")
    return JARVIS
