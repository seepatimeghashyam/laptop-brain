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
    monkeypatch.setattr(F, "summarize", lambda old: "summary")
    messages = []
    for i in range(F.MAX_TURNS_KEPT + 3):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})

    out = F.compact(messages)

    assert len([m for m in out if m["role"] == "user"]) == F.MAX_TURNS_KEPT
    assert F.state["summary"] == "summary"
