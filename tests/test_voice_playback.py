"""Spoken replies must be complete, ordered, and never overlap (both pages)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRIDAY_DIR = ROOT / "friday"
PAGES = ("friday_ui.html", "simple_chat.html")


def _html(name):
    return (FRIDAY_DIR / name).read_text(encoding="utf-8")


def _splitter_source(html):
    body = re.search(r"function splitSpeech\(text, max = SPEECH_CHUNK\) \{.*?\n\}",
                     html, re.S)
    assert body, "splitSpeech() is gone"
    return body.group(0)


def _chunk_chars(html):
    m = re.search(r"const SPEECH_CHUNK = (\d+);", html)
    assert m, "SPEECH_CHUNK is gone"
    return int(m.group(1))


@pytest.mark.parametrize("name", PAGES)
def test_replies_are_not_truncated_before_speaking(name):
    html = _html(name)

    assert "slice(0, 900)" not in html
    assert "async function speak(text)" in html
    assert "for (const c of chunks) ttsQueue.push(c);" in html


@pytest.mark.parametrize("name", PAGES)
def test_a_new_reply_replaces_the_older_voice(name):
    html = _html(name)

    assert "let speechToken = 0;" in html
    assert "function stopSpeech(" in html
    assert "const token = ++speechToken;" in html
    # A stale chunk is dropped right after its fetch and after playback.
    assert html.count("if (token !== speechToken) return;") >= 2
    # Sending a message (typed or microphone) cuts off the old reply.
    assert "stopSpeech();                       // never talk over a new question" in html
    # The next chunk is synthesized while the current one plays.
    assert "let next = fetchSpeech(ttsQueue[0]);" in html


@pytest.mark.parametrize("name", PAGES)
def test_the_chunker_matches_when_run(name, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    html = _html(name)
    max_chars = _chunk_chars(html)
    script = tmp_path / "chunk.js"
    script.write_text(
        f"const SPEECH_CHUNK = {max_chars};\n"
        + _splitter_source(html)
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
