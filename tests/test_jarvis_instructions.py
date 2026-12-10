import os

import pytest


@pytest.fixture
def instr(jarvis, monkeypatch):
    monkeypatch.setattr(jarvis, "_INSTRUCTION_CACHE", {"key": None, "text": ""})
    return jarvis


def test_precedence_jarvis_then_agents_then_claude(instr, tmp_path):
    assert instr.instruction_path() is None
    (tmp_path / "CLAUDE.md").write_text("claude", encoding="utf-8")
    assert instr.instruction_path().name == "CLAUDE.md"
    (tmp_path / "AGENTS.md").write_text("agents", encoding="utf-8")
    assert instr.instruction_path().name == "AGENTS.md"
    (tmp_path / "JARVIS.md").write_text("jarvis", encoding="utf-8")
    assert instr.instruction_path().name == "JARVIS.md"


def test_project_instructions_block_and_cache(instr, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Use tabs.\nRun pytest first.", encoding="utf-8")
    text = instr.project_instructions()
    assert "AGENTS.md" in text
    assert "Use tabs." in text
    assert text.startswith("[PROJECT INSTRUCTIONS")
    assert text.endswith("[END PROJECT INSTRUCTIONS]")

    # Cached until the file changes.
    assert instr.project_instructions() == text
    (tmp_path / "AGENTS.md").write_text("Use spaces.", encoding="utf-8")
    os.utime(tmp_path / "AGENTS.md", None)
    instr._INSTRUCTION_CACHE["key"] = None
    assert "Use spaces." in instr.project_instructions()


def test_cap_keeps_the_start(instr, tmp_path):
    (tmp_path / "JARVIS.md").write_text("A" * 9000, encoding="utf-8")
    text = instr.project_instructions()
    assert "A" * instr.INSTRUCTION_MAX in text
    assert "A" * (instr.INSTRUCTION_MAX + 1) not in text


def test_system_prompt_embeds_instructions(instr, tmp_path):
    (tmp_path / "JARVIS.md").write_text("Never edit generated/ files.", encoding="utf-8")
    prompt = instr.system_prompt()
    assert "Never edit generated/ files." in prompt
    assert prompt.index("[PROJECT INSTRUCTIONS") < prompt.index("[END PROJECT INSTRUCTIONS]")


def test_init_writes_a_starter_and_refuses_to_clobber(instr, tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    instr.write_project_instructions()
    target = tmp_path / "JARVIS.md"
    assert target.exists()
    body = target.read_text(encoding="utf-8")
    assert "project instructions for JARVIS" in body
    assert "Python" in body

    target.write_text("custom", encoding="utf-8")
    instr.write_project_instructions()
    assert target.read_text(encoding="utf-8") == "custom"
