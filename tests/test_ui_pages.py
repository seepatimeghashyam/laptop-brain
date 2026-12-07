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


@pytest.mark.parametrize("name", PAGES)
def test_pages_can_attach_and_show_images(name):
    html = (ROOT / name).read_text(encoding="utf-8")

    assert 'id="attach"' in html and 'id="screenBtn"' in html
    assert 'id="filePick"' in html and 'accept="image/*"' in html
    assert "function showShot(" in html and "function uploadImage(" in html
    assert "shotUrl(m.image)" in html
    assert "payload.image = image.name" in html
    # Uploads are fetched by <img>, so the token must ride in the URL.
    assert "const shotUrl = (name) =>" in html
    assert "encodeURIComponent(FRIDAY_TOKEN)" in html

