import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep the UI import light: no Sapi5/COM init during tests.
os.environ.setdefault("FRIDAY_NO_TTS", "1")

import JARVIS  # noqa: E402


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
