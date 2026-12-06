"""Untrusted web/file content taints a turn; risky tools then need a user's okay."""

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
