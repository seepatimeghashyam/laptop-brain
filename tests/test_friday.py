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
