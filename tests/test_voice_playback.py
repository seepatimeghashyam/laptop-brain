"""Spoken replies must be complete, ordered, and never overlap."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "friday_ui.html").read_text(encoding="utf-8")


def _splitter_source():
    body = re.search(r"function splitSpeech\(text, max = SPEECH_CHUNK\) \{.*?\n\}",
                     HTML, re.S)
    assert body, "splitSpeech() is gone from friday_ui.html"
    return body.group(0)


def _chunk_chars():
    m = re.search(r"const SPEECH_CHUNK = (\d+);", HTML)
    assert m, "SPEECH_CHUNK is gone from friday_ui.html"
    return int(m.group(1))


def test_replies_are_not_truncated_before_speaking():
    assert "slice(0, 900)" not in HTML
    assert "async function speak(text)" in HTML
    assert "for (const c of chunks) ttsQueue.push(c);" in HTML


def test_a_new_reply_replaces_the_older_voice():
    assert "let speechToken = 0;" in HTML
    assert "function stopSpeech(" in HTML
    assert "const token = ++speechToken;" in HTML
    # A stale chunk is dropped right after its fetch and after playback.
    assert HTML.count("if (token !== speechToken) return;") >= 2
    # Sending a message (typed or microphone) cuts off the old reply.
    assert "stopSpeech();                       // never talk over a new question" in HTML


def test_the_chunker_matches_when_run(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    max_chars = _chunk_chars()
    script = tmp_path / "chunk.js"
    script.write_text(
        f"const SPEECH_CHUNK = {max_chars};\n"
        + _splitter_source()
        + r"""
function clean(s) { return s.replace(/\s+/g, ''); }
const long = 'word '.repeat(900).trim();          // 4499 chars, one run-on
const parts = splitSpeech(long);
const results = {
  chunks: parts.length,
  biggest: Math.max(...parts.map(p => p.length)),
  contentKept: clean(parts.join('')) === clean(long),
  noted: splitSpeech('One. Two. Three.').join(' '),
};
console.log(JSON.stringify(results));
""",
        encoding="utf-8",
    )
    out = subprocess.run([node, str(script)], capture_output=True, text=True,
                         timeout=60, check=True)
    got = json.loads(out.stdout)

    assert got["biggest"] <= max_chars
    assert got["chunks"] >= 4499 // max_chars     # the whole reply is queued
    assert got["contentKept"] is True             # no words dropped, only re-split
    assert got["noted"] == "One. Two. Three."
