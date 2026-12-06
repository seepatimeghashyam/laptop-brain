"""Repeated and promise-only replies are detected and retried instead of shown twice."""

import pytest

import friday_ui as ui


@pytest.fixture
def server(friday, monkeypatch):
    monkeypatch.setattr(ui, "STATE", {"chat_id": None, "messages": [], "summary": ""})
    monkeypatch.setattr(ui.F, "context_message", lambda *a, **k: {"role": "system", "content": ""})
    return ui


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _Chunk:
    prompt_eval_count = 12
    eval_count = 4

    def __init__(self, content=""):
        self.message = _Msg(content)


def _scripted(*texts):
    """A fake chat_stream that returns one reply per call and records contexts."""
    calls = []

    def stream(**kw):
        calls.append(kw)
        text = texts[len(calls) - 1]
        yield _Chunk(text)

    stream.calls = calls
    return stream


def test_is_continuation_accepts_short_approvals():
    for text in ("yes", "yes, do it", "go ahead", "Continue!", "okay proceed", "keep going."):
        assert ui.F.is_continuation(text), text
    for text in ("yes but check the logs first", "what is next", "no", ""):
        assert not ui.F.is_continuation(text), text


def test_promises_action_finds_the_offer():
    assert ui.F.promises_action("I'll scan those folders for you.")
    assert ui.F.promises_action("Let me search the web for that.")
    assert not ui.F.promises_action("I'll think about it.")
    assert not ui.F.promises_action("Should I search the web?")


def test_plan_only_is_detected():
    assert ui.F.is_plan_only("Sure, let me check the internet for that.")
    assert ui.F.is_plan_only("Alright, I'll look through the files.")
    assert not ui.F.is_plan_only("The files are in the project folder.")
    assert not ui.F.is_plan_only("Let me check - is that what you meant?")
    assert not ui.F.is_plan_only("Alright, I checked: 19.7 GB free on C.")


def test_similar_reply_compares_word_sets():
    a = "Spain won the 2026 World Cup after beating Argentina."
    assert ui.F.similar_reply(a, "Spain won the 2026 World Cup after beating Argentina.")
    assert ui.F.similar_reply(a, "Spain won the 2026 World Cup, beating Argentina.")
    assert not ui.F.similar_reply(a, "It is 22 degrees and sunny in Tokyo.")


def test_last_assistant_text_skips_tool_rows():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "first"},
        {"role": "tool", "tool_name": "x", "content": "result"},
        {"role": "assistant", "content": "latest"},
    ]

    assert ui.F.last_assistant_text(msgs) == "latest"


def test_run_turn_retries_a_repeated_reply(server, monkeypatch):
    server.open_chat(None)
    server.STATE["messages"] = [
        {"role": "user", "content": "what is 2+2"},
        {"role": "assistant", "content": "It is four."},
    ]
    stream = _scripted("It is four.", "Four. Anything else?")
    monkeypatch.setattr(server.F, "chat_stream", stream)

    reply, trace = server.run_turn("and 3+3?")

    assert reply == "Four. Anything else?"
    assert len(stream.calls) == 2
    assert "[PROGRESS]" in stream.calls[1]["messages"][-1]["content"]
    answers = [m for m in server.STATE["messages"]
               if m["role"] == "assistant" and m.get("content")]
    assert answers[-1]["content"] == "Four. Anything else?"
    assert not any(m["content"] == "It is four." for m in answers[1:])


def test_run_turn_retries_a_plan_without_a_tool(server, monkeypatch):
    server.open_chat(None)
    stream = _scripted("Sure, let me check the internet for that.", "The answer is 42.")
    monkeypatch.setattr(server.F, "chat_stream", stream)

    reply, _ = server.run_turn("what is the answer?")

    assert reply == "The answer is 42."
    assert "[PROGRESS]" in stream.calls[1]["messages"][-1]["content"]


def test_run_turn_nudges_a_promised_action_after_approval(server, monkeypatch):
    server.open_chat(None)
    server.STATE["messages"] = [
        {"role": "user", "content": "check the logs"},
        {"role": "assistant", "content": "I'll scan those folders now."},
    ]
    stream = _scripted("Scanned - nothing unusual.")
    monkeypatch.setattr(server.F, "chat_stream", stream)

    server.run_turn("yes, do it")

    ctx = stream.calls[0]["messages"][-1]["content"]
    assert "approved the action you promised" in ctx


def test_run_turn_stops_after_one_retry(server, monkeypatch):
    server.open_chat(None)
    server.STATE["messages"] = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "Same answer."},
    ]
    stream = _scripted("Same answer.", "Same answer.")
    monkeypatch.setattr(server.F, "chat_stream", stream)

    reply, _ = server.run_turn("new question")

    assert reply == "Same answer."
    assert len(stream.calls) == 2
