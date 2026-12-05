"""Study mode: extract notes, chunk them, keep progress, teach one concept at a time."""


def test_chunks_split_on_headings(jarvis):
    text = "# Algebra\n" + "x " * 100 + "\n\n# Geometry\n" + "y " * 100
    chunks = jarvis._study_chunks("notes.md", [(1, text)])
    assert len(chunks) == 2
    assert chunks[0]["text"].startswith("# Algebra")
    assert chunks[1]["text"].startswith("# Geometry")


def test_study_session_from_folder(jarvis, tmp_path):
    notes = tmp_path / "MATHS"
    notes.mkdir()
    (notes / "unit1.md").write_text("# Unit 1\nA matrix is a grid of numbers.", encoding="utf-8")
    jarvis.state["root"] = tmp_path

    jarvis.study_command(str(notes))

    assert jarvis.state["study"]["title"] == "MATHS"
    assert (tmp_path / ".jarvis" / "study.md").exists()
    assert "matrix" in jarvis.study_prompt()


def test_study_next_advances(jarvis, tmp_path):
    notes = tmp_path / "MATHS"
    notes.mkdir()
    (notes / "unit1.md").write_text("# One\n" + "a " * 2000 + "\n# Two\n" + "b " * 2000, encoding="utf-8")
    jarvis.state["root"] = tmp_path
    jarvis.study_command(str(notes))
    first = jarvis.state["study"]["i"]

    jarvis.study_command("next")

    assert jarvis.state["study"]["i"] == first + 1


def test_study_off_clears_session(jarvis, tmp_path):
    notes = tmp_path / "MATHS"
    notes.mkdir()
    (notes / "unit1.md").write_text("# One\ntext", encoding="utf-8")
    jarvis.state["root"] = tmp_path
    jarvis.study_command(str(notes))

    jarvis.study_command("off")

    assert jarvis.state["study"] is None
    assert jarvis.study_prompt() == ""
