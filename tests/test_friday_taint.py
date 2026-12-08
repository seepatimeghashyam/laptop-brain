"""Untrusted web/file content taints a turn; risky tools then need a user's okay."""

import pytest

import FRIDAY as F


def test_web_result_is_wrapped_and_taints(friday, monkeypatch):
    monkeypatch.setitem(F.DISPATCH, "web_search", lambda a: "result text")

    out = F.call_tool("web_search", {"query": "anything"})

    assert out.startswith(F._UNTRUSTED_OPEN)
    assert out.rstrip().endswith(F._UNTRUSTED_CLOSE)
    assert "result text" in out
    assert friday.state["tainted"] is True


def test_dangerous_tool_is_blocked_while_tainted_in_the_ui(friday, monkeypatch):
    called = []
    monkeypatch.setitem(F.DISPATCH, "run_command", lambda a: called.append(a) or "ran")
    friday.state.update(tainted=True, ui=True)

    out = F.call_tool("run_command", {"command": "del something"})

    assert "Confirmation needed" in out
    assert called == []


def test_internal_file_read_does_not_taint(friday, monkeypatch, tmp_path):
    monkeypatch.setattr(F, "BASE_DIR", tmp_path)
    monkeypatch.setitem(F.DISPATCH, "read_file", lambda a: "text")
    friday.state["cwd"] = tmp_path
    (tmp_path / "note.txt").write_text("text", encoding="utf-8")

    F.call_tool("read_file", {"path": str(tmp_path / "note.txt")})

    assert friday.state["tainted"] is False


def test_external_file_read_taints(friday, monkeypatch, tmp_path):
    monkeypatch.setattr(F, "BASE_DIR", tmp_path / "app")
    monkeypatch.setitem(F.DISPATCH, "read_file", lambda a: "text")
    friday.state["cwd"] = tmp_path
    outside = tmp_path / "outside.txt"
    outside.write_text("text", encoding="utf-8")

    F.call_tool("read_file", {"path": str(outside)})

    assert friday.state["tainted"] is True


def test_ui_confirmation_never_waits_on_stdin(friday, monkeypatch):
    friday.state.update(ui=True, confirm=True)

    def explode(_prompt):
        raise AssertionError("input() must not be called from the UI")

    monkeypatch.setattr("builtins.input", explode)

    assert friday.ask_ok("really?", force=True) is False


def test_terminal_confirmation_honours_yes(friday, monkeypatch):
    friday.state.update(ui=False, confirm=True)
    monkeypatch.setattr("builtins.input", lambda _p: "yes")

    assert friday.ask_ok("really?", force=True) is True
    monkeypatch.setattr("builtins.input", lambda _p: "no")
    assert friday.ask_ok("really?", force=True) is False


@pytest.mark.parametrize("command", [
    "Get-Content notes.txt",
    "gc notes.txt",
    "cat notes.txt",
    "type notes.txt",
    "Get-ChildItem | Get-Content",
    "Select-String secret notes.txt",
    "curl https://example.com",
    "curl.exe https://example.com",
    "Invoke-WebRequest https://example.com",
    "iwr https://example.com",
])
def test_content_reading_commands_are_detected(command):
    assert F._command_reads_content(command) is True


@pytest.mark.parametrize("command", [
    'python -c "print(type(x))"',
    "Get-ChildItem cat*",
    "echo cat",
    "python script.py",
    "git status",
])
def test_ordinary_commands_are_not_false_positives(command):
    assert F._command_reads_content(command) is False


def test_content_reading_command_taints_and_wraps_output(friday, monkeypatch):
    monkeypatch.setitem(F.DISPATCH, "run_command", lambda a: "secret file contents")
    friday.state["tainted"] = False

    out = F.call_tool("run_command", {"command": "Get-Content notes.txt"})

    assert friday.state["tainted"] is True
    assert out.startswith(F._UNTRUSTED_OUTPUT_OPEN)
    assert out.rstrip().endswith(F._UNTRUSTED_OUTPUT_CLOSE)
    assert "secret file contents" in out


def test_ordinary_command_does_not_taint(friday, monkeypatch):
    monkeypatch.setitem(F.DISPATCH, "run_command", lambda a: "clean")
    friday.state["tainted"] = False

    out = F.call_tool("run_command", {"command": "git status"})

    assert friday.state["tainted"] is False
    assert out == "clean"
