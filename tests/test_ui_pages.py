"""The chat page keeps replies readable, renders markdown, and hides tool output."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRIDAY_DIR = ROOT / "friday"
PAGE = "chat.html"


def _html():
    return (FRIDAY_DIR / PAGE).read_text(encoding="utf-8")


def test_message_column_stacks_bubble_and_trace():
    html = _html()

    assert ".msg{display:flex; flex-direction:column" in html
    assert ".msg.user{align-items:flex-end}" in html
    assert ".msg.bot{align-items:flex-start}" in html


def test_trace_shows_tool_names_not_raw_results():
    html = _html()

    assert "function traceSummary(" in html
    assert "tr.textContent = 'used ' + traceSummary(d.trace);" in html
    assert "x.tool + ': ' + x.result" not in html


def test_pages_can_attach_and_show_images():
    html = _html()

    assert 'id="attach"' in html and 'id="screenBtn"' in html
    assert 'id="filePick"' in html and 'accept="image/*"' in html
    assert "function showShot(" in html and "function uploadImage(" in html
    assert "shotUrl(m.image)" in html
    assert "payload.image = image.name" in html
    # Uploads are fetched by <img>, so the token must ride in the URL.
    assert "const shotUrl = (name) =>" in html
    assert "encodeURIComponent(FRIDAY_TOKEN)" in html


def test_replies_are_rendered_as_markdown():
    html = _html()

    assert "function renderMarkdown(" in html
    # Assistant text goes through the renderer, never through pre-wrap.
    assert "b.innerHTML = renderMarkdown(reply);" in html
    assert "b.textContent = d.reply" not in html


def test_markdown_output_is_escaped_before_it_is_trusted():
    html = _html()

    assert "function esc(" in html
    # Escaping happens before any tag is produced.
    assert "inlineMd(esc(" in html
    assert re.search(r"function safeUrl\(", html)
    # Only http(s) and mailto links are kept.
    assert r"/^(https?:\/\/|mailto:)/i" in html


def test_code_blocks_have_a_copy_button():
    html = _html()

    assert "function codeBlock(" in html
    assert 'class="copybtn"' in html
    assert "navigator.clipboard.writeText" in html
    assert re.search(r"\.copybtn\{", html)


def test_the_page_reports_context_usage_and_thinking_time():
    html = _html()

    assert 'id="usageChip"' in html
    assert "function showUsage(" in html
    assert "showUsage(d.usage)" in html
    assert "const approx = u.estimated ? '≈' : '';" in html
    assert "'Thought for ' + waited.toFixed(1) + 's'" in html


def test_the_page_can_export_the_chat():
    html = _html()

    assert 'id="btnExport"' in html
    assert "function chatAsMarkdown(" in html
    assert "a.download = name + '.md';" in html


def test_the_rail_can_be_collapsed_and_restored():
    html = _html()

    assert 'id="btnRail"' in html and 'id="btnRailClose"' in html
    assert "html.rail-collapsed #rail{transform:translateX(-100%)}" in html
    assert "localStorage.setItem('friday.rail'" in html
    assert "localStorage.getItem('friday.rail')" in html
    # The state is restored before paint, so the rail never flashes.
    assert html.index("localStorage.getItem('friday.rail')") < html.index("<body")


def test_the_theme_is_true_black():
    html = _html()

    assert "--bg:#050608" in html
    assert "--rail:#000000" in html


def test_a_reply_can_be_stopped():
    html = _html()

    assert 'id="stop"' in html and "$('stop').onclick = abortTurn;" in html
    assert "chatAbort.abort()" in html
    assert "signal," in html            # the fetch stream is actually aborted
    # Stop also tells the server, so the dropped turn is not saved.
    assert "fetch('/api/stop'" in html


def test_a_picture_waits_for_its_upload():
    html = _html()

    assert "let uploadTask = null;" in html
    assert "if (uploadTask) { try { await uploadTask; } catch (e) {} }" in html
    assert "queueUpload(f)" in html and "uploadImage(f)" not in html


def test_failed_posts_are_surfaced():
    html = _html()

    assert "async function post(path, body)" in html
    assert "if (!r.ok) throw new Error((await r.text())" in html


def test_the_rail_groups_chats_by_date():
    html = _html()

    assert "function chatGroup(ts)" in html
    assert "'Previous 7 days'" in html
    assert ".groupLabel{" in html
    assert "label.className = 'groupLabel';" in html


def test_the_composer_offers_a_model_picker_and_grows_with_long_input():
    html = _html()

    assert 'id="modelBtn"' in html and 'id="modelMenu"' in html
    assert "function paintModelMenu(" in html
    assert "document.addEventListener('click'" in html   # the menu closes on an outside click
    assert "function growInp()" in html
    assert "$('inp').addEventListener('input', growInp);" in html


def test_settings_can_turn_the_laptop_tools_off():
    html = _html()

    assert 'id="toolsToggle"' in html and 'id="settingsOverlay"' in html
    assert "post('/api/settings', {tools: on})" in html
    assert "chat only" in html


def test_an_untouched_chat_shows_a_welcome_not_a_fake_reply():
    html = _html()

    assert "function welcomeNode()" in html
    assert '"What\'s on your mind?"' in html
    assert "I'm awake" not in html


def test_a_blocked_command_reaches_the_person_not_just_the_hover():
    html = _html()

    assert "/^Confirmation needed/i" in html
    assert ".notice{" in html
    assert "note.className = 'notice';" in html


def test_the_orb_is_gone():
    html = _html()

    assert "<canvas" not in html
    assert "requestAnimationFrame(frame)" not in html
    assert not (FRIDAY_DIR / "friday_ui.html").exists()
    assert not (FRIDAY_DIR / "simple_chat.html").exists()


def _renderer_source(html):
    start = html.index("function esc(s)")
    end = html.index("/* ---------------------------------------------------------------- copy */")
    return html[start:end]


@pytest.mark.parametrize("case", [
    ("# Title", "<h1>Title</h1>"),
    ("**bold**", "<strong>bold</strong>"),
    ("`x = 1`", "<code>x = 1</code>"),
    ("$-2^{n-1}$", "<sup>n-1</sup>"),
    ("$5 and $10 cost", "$5 and $10 cost"),
    ("- one\n- two", "<li>one</li>"),
    ("1. one\n2. two", "<ol>"),
    ("| a | b |\n| --- | --- |\n| 1 | 2 |", "<table>"),
    ("> quoted", "<blockquote>"),
    ("```python\nprint(1)\n```", 'class="codeblock"'),
])
def test_the_renderer_produces_the_expected_html(case, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    source, expected = case
    script = tmp_path / "md.js"
    script.write_text(
        _renderer_source(_html())
        + "\nconst cases = " + json.dumps([source]) + ";\n"
        + "console.log(renderMarkdown(cases[0]));\n",
        encoding="utf-8",
    )
    out = subprocess.run([node, str(script)], capture_output=True, text=True,
                         timeout=60, encoding="utf-8")

    assert out.returncode == 0, out.stderr
    assert expected in out.stdout


def test_the_renderer_cannot_be_made_to_emit_script(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    payloads = [
        "<img src=x onerror=alert(1)>",
        "**<script>alert(1)</script>**",
        "[click](javascript:alert(1))",
        "`</code><script>alert(1)</script>`",
        "```\n<script>alert(1)</script>\n```",
    ]
    script = tmp_path / "md_safe.js"
    script.write_text(
        _renderer_source(_html())
        + "\nconst cases = " + json.dumps(payloads) + ";\n"
        + "for (const c of cases) console.log(renderMarkdown(c));\n",
        encoding="utf-8",
    )
    out = subprocess.run([node, str(script)], capture_output=True, text=True,
                         timeout=60, encoding="utf-8")

    assert out.returncode == 0, out.stderr
    lowered = out.stdout.lower()
    # No live tag may survive, even inside emphasis or a code block.
    assert "<script" not in lowered
    assert "<img" not in lowered
    assert 'href="javascript' not in lowered
