"""The chat pages keep replies readable and hide raw tool output."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRIDAY_DIR = ROOT / "friday"
PAGES = ("friday_ui.html", "simple_chat.html")


@pytest.mark.parametrize("name", PAGES)
def test_message_column_stacks_bubble_and_trace(name):
    html = (FRIDAY_DIR / name).read_text(encoding="utf-8")

    assert ".msg{display:flex; flex-direction:column" in html
    assert ".msg.user{align-items:flex-end}" in html
    assert ".msg.bot{align-items:flex-start}" in html


@pytest.mark.parametrize("name", PAGES)
def test_trace_shows_tool_names_not_raw_results(name):
    html = (FRIDAY_DIR / name).read_text(encoding="utf-8")

    assert "function traceSummary(" in html
    assert "tr.textContent = 'used ' + traceSummary(d.trace);" in html
    assert "x.tool + ': ' + x.result" not in html


@pytest.mark.parametrize("name", PAGES)
def test_pages_can_attach_and_show_images(name):
    html = (FRIDAY_DIR / name).read_text(encoding="utf-8")

    assert 'id="attach"' in html and 'id="screenBtn"' in html
    assert 'id="filePick"' in html and 'accept="image/*"' in html
    assert "function showShot(" in html and "function uploadImage(" in html
    assert "shotUrl(m.image)" in html
    assert "payload.image = image.name" in html
    # Uploads are fetched by <img>, so the token must ride in the URL.
    assert "const shotUrl = (name) =>" in html
    assert "encodeURIComponent(FRIDAY_TOKEN)" in html


def test_orb_animation_is_capped_to_spare_the_igpu():
    html = (FRIDAY_DIR / "friday_ui.html").read_text(encoding="utf-8")

    assert "Math.min(devicePixelRatio || 1, 1.25)" in html
    assert "const FRAME_MS = 33" in html and "const IDLE_FRAME_MS = 50" in html
    assert "length: 18" in html
    assert "uiState === 'idle' ? IDLE_FRAME_MS : FRAME_MS" in html

