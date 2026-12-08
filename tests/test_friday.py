"""FRIDAY F-1/F-2/F-3: placeholder guard, compaction, and body outside the cached prefix."""

import FRIDAY as F


def test_placeholder_arguments_are_rejected(monkeypatch):
    monkeypatch.setitem(F.DISPATCH, "read_file", lambda a: "should not run")

    out = F.call_tool("read_file", {"path": "<path>"})

    assert out.startswith("Tool error") and "placeholder" in out


def test_real_arguments_run(monkeypatch):
    monkeypatch.setitem(F.DISPATCH, "read_file", lambda a: "ok")

    assert F.call_tool("read_file", {"path": "C:/real.txt"}) == "ok"


def test_body_is_not_in_the_cached_prompt(monkeypatch):
    monkeypatch.setattr(F, "read_persona", lambda: "")
    monkeypatch.setattr(F, "read_memory", lambda: "")
    monkeypatch.setattr(F, "body_status", lambda: "CPU 1%")

    prompt = F.system_prompt()

    assert "MY BODY RIGHT NOW" not in prompt
    assert F.body_message()["content"] == "[BODY NOW] CPU 1%"


def test_system_prompt_is_identical_between_turns(monkeypatch):
    monkeypatch.setattr(F, "read_persona", lambda: "persona text")
    monkeypatch.setitem(F.state, "cwd", "C:/one")

    first = F.system_prompt()
    monkeypatch.setitem(F.state, "cwd", "C:/two")
    second = F.system_prompt()

    assert first == second
    assert "C:/one" not in first and "C:/two" not in second


def test_system_prompt_uses_the_configured_user_note(monkeypatch):
    monkeypatch.setattr(F, "read_persona", lambda: "persona text")
    monkeypatch.setattr(F, "USER_NOTE", "CSE student at RVCE")

    assert "CSE student at RVCE" in F.system_prompt()


def test_clock_cwd_and_summary_live_in_the_volatile_message(monkeypatch):
    monkeypatch.setattr(F, "body_status", lambda: "CPU 1%")
    monkeypatch.setattr(F, "memory_context", lambda q="": "")
    monkeypatch.setattr(F, "_ram_warning", lambda: "[HOST LOAD] busy")
    monkeypatch.setitem(F.state, "cwd", "C:/work")

    text = F.context_message([{"role": "user", "content": "hi"}], None,
                             "we planned the rewrite")["content"]

    assert "[CLOCK]" in text
    assert "[WORKING DIR] C:/work" in text
    assert "we planned the rewrite" in text
    assert "[HOST LOAD] busy" in text
    assert text.rstrip().endswith("[BODY NOW] CPU 1%")


def test_compact_keeps_recent_turns(monkeypatch):
    monkeypatch.setattr(F, "summarize", lambda old, previous="": "summary")
    messages = []
    for i in range(F.MAX_TURNS_KEPT + 3):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})

    out = F.compact(messages)

    assert len([m for m in out if m["role"] == "user"]) == F.MAX_TURNS_KEPT
    assert F.state["summary"] == "summary"


def test_text_json_tool_call_is_extracted():
    calls, clean = F.extract_tool_calls('{"name": "read_file", "arguments": {"path": "notes.txt"}}')

    assert calls == [("read_file", {"path": "notes.txt"})]
    assert clean == ""


def test_pseudo_call_in_fence_is_extracted():
    calls, clean = F.extract_tool_calls('```\nread_file "notes.txt"\n```')

    assert calls == [("read_file", {"path": "notes.txt"})]
    assert "read_file" not in clean


def test_pseudo_call_with_parentheses_is_extracted():
    calls, _ = F.extract_tool_calls('```\nrun_command("dir")\n```')

    assert calls == [("run_command", {"command": "dir"})]


def test_plain_prose_is_not_a_tool_call():
    calls, clean = F.extract_tool_calls("read_file is one of my tools, and it works well.")

    assert calls == []
    assert clean.startswith("read_file is one")


def test_backticked_call_inside_prose_is_not_executed():
    text = 'Use `run_command("dir")` to see the files.'
    calls, clean = F.extract_tool_calls(text)

    assert calls == []
    assert clean == text


def test_two_backticked_calls_without_prose_are_not_treated_as_one():
    calls, _ = F.extract_tool_calls('`read_file "a.txt"` and `read_file "b.txt"`')

    assert calls == []


def test_whole_reply_backticked_call_is_executed():
    calls, clean = F.extract_tool_calls('`run_command("dir")`')

    assert calls == [("run_command", {"command": "dir"})]
    assert clean == ""


class _Chunk:
    def __init__(self, text):
        self.message = type("M", (), {"content": text, "tool_calls": []})()


def test_chat_stream_retries_once_without_think(monkeypatch):
    calls = []

    class _Client:
        def chat(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                raise TypeError("unexpected keyword argument 'think'")
            return iter([_Chunk("ok")])

    monkeypatch.setattr(F, "client", _Client())
    monkeypatch.setitem(F.state, "think_ok", True)
    monkeypatch.setitem(F.state, "think", True)

    out = "".join(c.message.content for c in F.chat_stream(model="m", messages=[]))

    assert out == "ok"
    assert len(calls) == 2
    assert "think" not in calls[1]


def test_live_printer_hides_a_fenced_command_call():
    out = []
    p = F.LivePrinter(emit=out.append)

    for piece in ("Let me check. ", "```", "run_command", '("dir")', "```"):
        p.feed(piece)
    p.finish()

    assert "".join(out).strip() == "Let me check."


def test_live_printer_hides_a_text_tool_call():
    out = []
    p = F.LivePrinter(emit=out.append)

    p.feed('Let me look. {"name": "list_files", "arguments": {}}')
    p.finish()

    assert "".join(out).strip() == "Let me look."


def test_live_printer_flushes_plain_text():
    out = []
    p = F.LivePrinter(emit=out.append)

    p.feed("hello ")
    p.feed("world")
    p.finish()

    assert "".join(out) == "hello world"
