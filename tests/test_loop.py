"""LOOP-2/3/4/5/7/9: history budgeting, meta answers, narration, shell handling."""

import os
import shutil


def test_cpu_name_is_probed_once(jarvis, monkeypatch):
    calls = []

    class Proc:
        stdout = "Test CPU\n"

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        return Proc()

    monkeypatch.setattr(jarvis, "_CPU_NAME", None)
    monkeypatch.setattr(jarvis.subprocess, "run", fake_run)

    assert jarvis._cpu_name() == "Test CPU"
    assert jarvis._cpu_name() == "Test CPU"
    assert len(calls) == 1


def test_fit_history_protects_newest_tool_result(jarvis):
    messages = [{"role": "user", "content": "read it"}]
    for i in range(3):
        messages.append({"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]})
        messages.append({"role": "tool", "tool_name": "read_file",
                         "content": f"result {i} " + "x" * 5000})

    jarvis.fit_history(messages, budget=1500)

    assert messages[-1]["content"].startswith("result 2")


def test_system_prompt_has_no_quotable_greeting(jarvis):
    prompt = jarvis.system_prompt()
    assert "Online. What are we working on?" not in prompt
    assert "never copy an example greeting" in prompt


def test_memory_regex_allows_update_intent(jarvis):
    jarvis.state["last_user"] = "can you update your memory and give me what you updated"
    out = jarvis.note("User prefers tea", kind="memory")
    assert out.startswith("Saved")


def test_meta_context_question_is_answered_in_code(jarvis):
    jarvis.state.update(ctx=32768, tools=[], prompt_tokens=0)
    out = jarvis.handle_meta_question("what is the current context tokens")
    assert "32768" in out


def test_meta_tools_question_is_answered_in_code(jarvis):
    jarvis.state["tools"] = [{"type": "function", "function": {"name": "read_file"}}]
    out = jarvis.handle_meta_question("which tools do you have")
    assert "read_file" in out


def test_meta_memory_question_reads_memory(jarvis):
    jarvis.MEMORY_FILE.write_text("# Working Memory\n- User: Sam\n", encoding="utf-8")
    out = jarvis.handle_meta_question("what do you remember")
    assert "Long-term memory" in out and "Sam" in out


def test_narration_detector(jarvis):
    assert jarvis.looks_like_narration(
        "Let's list the contents of the folder. Here's how we can do it: 1. open it")
    assert not jarvis.looks_like_narration("It's 42.")


def test_shell_handles_and_on_windows(jarvis):
    if os.name != "nt":
        return
    cmd = jarvis.shell_argv("cd sub && python app.py")
    if not shutil.which("pwsh"):
        assert cmd[0].lower().endswith("cmd.exe")
