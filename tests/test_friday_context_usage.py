"""Context usage must be readable from the UI and honest to the model.

Bug it pins down: prompt_tokens was tracked on every streamed chunk, but
/api/state never exposed it and neither page showed it, so FRIDAY answered
"how much of the context is filled" with "I don't have access to a real-time
token counter".
"""

import json

import friday_ui as ui
import pytest


@pytest.fixture
def server(friday, monkeypatch):
    monkeypatch.setattr(ui, "STATE", {"chat_id": None, "messages": [], "summary": ""})
    monkeypatch.setattr(ui, "current_chat",
                        lambda: {"id": "chat-test", "title": "Test", "messages": []})
    return ui


class TestContextUsage:
    def test_reports_tokens_used_and_the_window(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 12345)
        monkeypatch.setitem(server.F.state, "eval_tokens", 321)
        monkeypatch.setitem(server.F.state, "ctx", 49152)

        usage = server.context_usage()

        assert usage["prompt_tokens"] == 12345
        assert usage["ctx"] == 49152
        assert usage["percent"] == pytest.approx(25.1, abs=0.1)
        assert usage["eval_tokens"] == 321

    def test_percent_is_capped_at_a_hundred(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 99999)
        monkeypatch.setitem(server.F.state, "ctx", 1000)

        assert server.context_usage()["percent"] == 100.0

    def test_an_unknown_count_reads_as_zero_not_a_crash(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 0)
        monkeypatch.setitem(server.F.state, "ctx", 0)

        usage = server.context_usage()

        assert usage["prompt_tokens"] == 0
        assert usage["percent"] == 0.0


class TestStateEndpoint:
    def test_state_carries_usage(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 500)
        monkeypatch.setitem(server.F.state, "ctx", 1000)

        payload = json.loads(server.state_payload())

        assert payload["usage"]["prompt_tokens"] == 500
        assert payload["usage"]["percent"] == 50.0


class TestContextBlock:
    def test_the_prompt_tells_the_model_how_full_it_is(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 24576)
        monkeypatch.setitem(server.F.state, "ctx", 49152)

        block = server.F.context_usage_line()

        assert "24576" in block.replace(",", "")
        assert "49152" in block.replace(",", "")
        assert "50%" in block

    def test_an_unmeasured_turn_does_not_invent_a_number(self, server, monkeypatch):
        monkeypatch.setitem(server.F.state, "prompt_tokens", 0)
        monkeypatch.setitem(server.F.state, "ctx", 49152)

        assert server.F.context_usage_line() == ""
