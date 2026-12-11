"""Study mode must yield to what the user actually asked for.

Bug it pins down: study_prompt() was re-injected on every turn with a hard-coded
"Teach exactly ONE concept ... then STOP" template, at the end of the message
list where the model weighs it most. Asking for a folder summary therefore
produced the same lecture three times instead of an answer.
"""


def _study(friday, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text(
        "# Limits\n\nA limit describes the value a function approaches.\n\n"
        "## Continuity\n\nA function is continuous when small changes in x give small changes in f(x).\n",
        encoding="utf-8")
    subject, msg = friday.study_start(str(notes))
    assert subject, msg
    study = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study"] = study
    return study


class TestStudyYields:
    def test_folder_summary_is_not_a_study_request(self, friday):
        for text in ("summarise every file in this folder",
                     "read all the files and tell me what is in them",
                     "what is inside each file",
                     "give me a summary of the whole folder"):
            assert friday.study_yields(text), text

    def test_context_and_admin_questions_are_not_study_requests(self, friday):
        for text in ("how much of the context is filled",
                     "how many tokens have we used",
                     "which model are you running",
                     "export this chat"):
            assert friday.study_yields(text), text

    def test_a_genuine_study_answer_still_teaches(self, friday):
        for text in ("+3 is 0011",
                     "the 2's complement of 1010 is 0110",
                     "true",
                     "can you explain why the MSB is negative?"):
            assert not friday.study_yields(text), text

    def test_answer_that_mentions_a_file_still_teaches(self, friday):
        # "from the file" must not be mistaken for a folder-walking request.
        assert not friday.study_yields("from the notes, +3 is 0011")


class TestStudyPromptYield:
    def test_folder_request_suppresses_the_lecture_template(self, friday, tmp_path):
        study = _study(friday, tmp_path)

        block = friday.study_prompt(study, "summarise every file in this folder")

        assert "exactly ONE concept" not in block
        assert "two trap points" not in block
        assert "[STUDY MODE" in block
        assert "answer" in block.lower()

    def test_a_study_answer_keeps_the_lecture_template(self, friday, tmp_path):
        study = _study(friday, tmp_path)

        block = friday.study_prompt(study, "+3 is 0011")

        assert "exactly ONE concept" in block

    def test_yielding_leaves_the_session_state_alone(self, friday, tmp_path):
        study = _study(friday, tmp_path)
        before = dict(study)

        friday.study_prompt(study, "how much of the context is filled")

        assert study == before

    def test_yielding_does_not_inject_the_chunk_material(self, friday, tmp_path):
        study = _study(friday, tmp_path)

        block = friday.study_prompt(study, "summarise every file in this folder")

        assert "A limit describes the value" not in block
