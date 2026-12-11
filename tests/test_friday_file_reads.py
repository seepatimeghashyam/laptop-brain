"""A folder summary must come from reading the files, never from their names.

Bug this pins down: asked to "summarise every file in this folder", FRIDAY called
list_files, got three names, and then invented the contents of each one. It also
answered "Unit 2_KBR_FFs.pdf" with "KBR = Key Block Registers" the same way.
"""

import friday_ui as ui
import pytest


@pytest.fixture
def server(friday, monkeypatch):
    monkeypatch.setattr(ui, "STATE", {"chat_id": None, "messages": [], "summary": ""})
    monkeypatch.setattr(ui.F, "context_message", lambda *a, **k: {"role": "system", "content": ""})
    return ui


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name, arguments):
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _Chunk:
    prompt_eval_count = 12
    eval_count = 4

    def __init__(self, content="", tool_calls=None):
        self.message = _Msg(content, tool_calls)


class TestAskedForContents:
    def test_a_folder_summary_is_a_read_request(self, server):
        for text in ("summarise every file in this folder",
                     "read all the files and summarise them",
                     "what is inside unit 1a.pdf",
                     "give me the contents of each document",
                     "analyse the notes in this folder"):
            assert server.F.asked_for_contents(text), text

    def test_unrelated_questions_are_not_read_requests(self, server):
        for text in ("how much of the context is filled",
                     "what is 12*12",
                     "how are you feeling",
                     "explain 2's complement"):
            assert not server.F.asked_for_contents(text), text

    def test_a_question_about_a_document_concept_is_not_a_read_request(self, server):
        assert not server.F.asked_for_contents("what does the notes say about overflow?")


def _scripted(*steps):
    """steps are (content, [(tool, args), ...]) tuples, one model call each."""
    calls = []

    def stream(**kw):
        calls.append(kw)
        content, tools = steps[len(calls) - 1]
        yield _Chunk(content, [_Call(n, a) for n, a in tools])

    stream.calls = calls
    return stream


LISTED = ("", [("list_files", {"path": "C:\\notes"})])
READ = ("", [("read_file", {"path": "C:\\notes\\unit1.txt"})])
INVENTED = ("unit1.txt is about number systems. unit2.txt is about Karnaugh maps.")


class TestTheTurnIsRetried:
    def test_names_only_is_pushed_back_once(self, server, monkeypatch):
        server.open_chat(None)
        monkeypatch.setattr(server.F, "call_tool",
                            lambda name, args: "C:\\notes\nunit1.txt\nunit2.txt")
        stream = _scripted(
            (LISTED[0], LISTED[1]),
            ("", []),
            ("After reading them: unit1 covers number systems.", []),
        )
        monkeypatch.setattr(server.F, "chat_stream", stream)

        reply, _ = server.run_turn("summarise every file in this folder")

        assert "number systems" in reply
        nudged = stream.calls[2]["messages"][-1]["content"]
        assert "[PROGRESS]" in nudged
        assert "read_file" in nudged

    def test_a_real_read_is_not_pushed_back(self, server, monkeypatch):
        server.open_chat(None)
        monkeypatch.setattr(server.F, "call_tool", lambda name, args: "[p1]\nA limit is a value")
        stream = _scripted(
            (READ[0], READ[1]),
            ("The file explains limits.", []),
        )
        monkeypatch.setattr(server.F, "chat_stream", stream)

        reply, _ = server.run_turn("summarise every file in this folder")

        assert reply == "The file explains limits."
        assert len(stream.calls) == 2

    def test_an_unrelated_question_is_not_pushed_back(self, server, monkeypatch):
        server.open_chat(None)
        stream = _scripted(("It is 144.", []))
        monkeypatch.setattr(server.F, "chat_stream", stream)

        reply, _ = server.run_turn("what is 12*12")

        assert reply == "It is 144."
        assert len(stream.calls) == 1

    def test_it_gives_up_after_one_nudge(self, server, monkeypatch):
        server.open_chat(None)
        monkeypatch.setattr(server.F, "call_tool", lambda name, args: "unit1.txt")
        stream = _scripted(
            (LISTED[0], LISTED[1]),
            (INVENTED[0], []),
            (INVENTED[0], []),
        )
        monkeypatch.setattr(server.F, "chat_stream", stream)

        reply, _ = server.run_turn("summarise every file in this folder")

        assert reply == INVENTED[0]
        assert len(stream.calls) == 3


def test_the_system_prompt_forbids_describing_a_file_from_its_name():
    prompt = ui.F.system_prompt()

    assert "filename" in prompt.lower()
    assert "read" in prompt.lower()
