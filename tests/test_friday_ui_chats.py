"""UI chat layer: open, resume, persist, and run a turn against a saved chat."""

import json

import pytest

import friday_ui as ui


@pytest.fixture
def server(friday, monkeypatch):
    monkeypatch.setattr(ui, "STATE", {"chat_id": None, "messages": [], "summary": ""})
    monkeypatch.setattr(ui.F, "context_message", lambda *a, **k: {"role": "system", "content": ""})
    return ui


class _Msg:
    content = "hello back"
    tool_calls = []


class _Chunk:
    prompt_eval_count = 12
    eval_count = 4
    message = _Msg()


def _stream(**kw):
    yield _Chunk()


def test_open_chat_creates_and_saves(server):
    chat = server.open_chat(None)

    assert server.STATE["chat_id"] == chat["id"]
    assert [c["id"] for c in server.F.list_saved_chats()] == [chat["id"]]


def test_open_fresh_reuses_an_empty_chat(server):
    first = server.open_fresh_chat()

    again = server.open_fresh_chat()

    assert again["id"] == first["id"]
    assert len(server.F.list_saved_chats()) == 1


def test_run_turn_persists_and_autotitles(server, monkeypatch):
    monkeypatch.setattr(server.F, "chat_stream", _stream)
    server.open_chat(None)

    reply, trace = server.run_turn("who are you")

    assert reply == "hello back"
    assert trace == []
    saved = server.F.load_chat(server.STATE["chat_id"])
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["title"] == "who are you"


def test_run_turn_forwards_text_as_it_streams(server, monkeypatch):
    monkeypatch.setattr(server.F, "chat_stream", _stream)
    server.open_chat(None)
    seen = []

    server.run_turn("hi", on_delta=seen.append)

    assert "".join(seen) == "hello back"
    assert server.F.state["prompt_tokens"] == 12


def test_sse_frame_is_one_data_line(server):
    frame = server.sse_event({"type": "delta", "text": "a\nb"})

    assert frame.startswith(b"data: ") and frame.endswith(b"\n\n")
    assert json.loads(frame[6:]) == {"type": "delta", "text": "a\nb"}


def test_open_chat_resumes_messages_and_summary(server):
    first = server.F.new_chat()
    server.F.append_message(first, "user", "remember the plan")
    server.F.append_message(first, "assistant", "noted")
    first["summary"] = "we made a plan"
    server.F.save_chat(first)

    chat = server.open_chat(first["id"])

    assert server.STATE["messages"] == chat["messages"]
    assert server.STATE["summary"] == "we made a plan"
    assert server.F.state["summary"] == "we made a plan"


def test_switching_chats_keeps_each_history_separate(server):
    a = server.F.new_chat()
    server.F.append_message(a, "user", "chat A")
    b = server.F.new_chat()
    server.F.append_message(b, "user", "chat B")

    server.open_chat(a["id"])
    assert server.STATE["messages"][-1]["content"] == "chat A"

    server.open_chat(b["id"])
    assert server.STATE["messages"][-1]["content"] == "chat B"
