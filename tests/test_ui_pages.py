"""The chat pages keep replies readable and hide raw tool output."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("friday_ui.html", "simple_chat.html")


@pytest.mark.parametrize("name", PAGES)
def test_message_column_stacks_bubble_and_trace(name):
    html = (ROOT / name).read_text(encoding="utf-8")

    assert ".msg{display:flex; flex-direction:column" in html
    assert ".msg.user{align-items:flex-end}" in html
    assert ".msg.bot{align-items:flex-start}" in html


@pytest.mark.parametrize("name", PAGES)
def test_trace_shows_tool_names_not_raw_results(name):
    html = (ROOT / name).read_text(encoding="utf-8")

    assert "function traceSummary(" in html
    assert "tr.textContent = 'used ' + traceSummary(d.trace);" in html
    assert "x.tool + ': ' + x.result" not in html
