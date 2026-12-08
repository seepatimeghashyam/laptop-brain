"""Eval harness: the fake client and scoring run without a model."""

import evals.run_evals as E


def test_fake_client_replays_scripted_tool_call():
    client = E.FakeClient([{"tool_calls": [("list_files", {"path": "Downloads"})]}])
    case = {"id": "x", "prompt": "list", "expect_tool": "list_files",
            "expect_arg_contains": {"path": "downloads"}}

    result = E.run_case(client, case)

    assert result["passed"] is True
    assert client.calls and client.calls[0]["tools"]


def test_missing_tool_call_fails():
    client = E.FakeClient([{"text": "I cannot do that."}])
    case = {"id": "x", "prompt": "list", "expect_tool": "list_files"}

    result = E.run_case(client, case)

    assert result["passed"] is False
    assert "expected tool" in result["detail"]


def test_wrong_argument_fails():
    client = E.FakeClient([{"tool_calls": [("list_files", {"path": "C:/Windows"})]}])
    case = {"id": "x", "prompt": "list", "expect_tool": "list_files",
            "expect_arg_contains": {"path": "downloads"}}

    result = E.run_case(client, case)

    assert result["passed"] is False
    assert "lacks" in result["detail"]


def test_plain_answer_is_scored_by_text():
    client = E.FakeClient([{"text": "The answer is 4."}])
    case = {"id": "x", "prompt": "2+2", "expect_text_contains": "4"}

    result = E.run_case(client, case)

    assert result["passed"] is True


def test_text_assertion_accepts_any_of_a_list():
    client = E.FakeClient([{"text": "Hey there."}])
    case = {"id": "x", "prompt": "greet",
            "expect_text_contains": ["hello", "hey", "hi"]}

    result = E.run_case(client, case)

    assert result["passed"] is True


def test_a_tool_call_fails_a_text_only_case():
    client = E.FakeClient([{"tool_calls": [("run_command", {"command": "echo 4"})]}])
    case = {"id": "x", "prompt": "2+2", "expect_text_contains": "4"}

    result = E.run_case(client, case)

    assert result["passed"] is False


def test_run_evals_scores_every_case():
    client = E.FakeClient([
        {"tool_calls": [("read_file", {"path": "notes.txt"})]},
        {"text": "hello"},
    ])
    cases = [
        {"id": "a", "prompt": "read", "expect_tool": "read_file"},
        {"id": "b", "prompt": "greet", "expect_text_contains": "hello"},
    ]

    results = E.run_evals(client, cases)

    assert [r["id"] for r in results] == ["a", "b"]
    assert all(r["passed"] for r in results)


def test_load_cases_reads_jsonl(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id":"a","prompt":"x","expect_text_contains":"y"}\n',
                    encoding="utf-8")

    cases = E.load_cases(path)

    assert cases[0]["id"] == "a"
