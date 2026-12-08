"""FRIDAY study mode: extraction, chunking, scheduling ladder, mistakes, prompt."""

import json


def _subject(friday, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text(
        "# Limits\n\nA limit describes the value a function approaches.\n\n"
        "## Continuity\n\nA function is continuous when small changes in x give small changes in f(x).\n",
        encoding="utf-8")
    subject, msg = friday.study_start(str(notes))
    assert subject, msg
    return subject


def test_study_start_chunks_a_text_file(friday, tmp_path):
    subject = _subject(friday, tmp_path)

    assert subject["chunks"]
    assert all(c["id"] for c in subject["chunks"])
    assert (friday.STUDY_DIR / f"{subject['slug']}.json").exists()


def test_correct_answer_climbs_the_ladder(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    cid = subject["chunks"][0]["id"]

    out = friday.study_grade(subject, cid, "correct")

    saved = json.loads((friday.STUDY_DIR / f"{subject['slug']}.json").read_text(encoding="utf-8"))
    assert saved["schedule"][cid]["level"] == 1
    assert "next review" in out.lower()


def test_missed_answer_resets_level_and_logs_mistake(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    cid = subject["chunks"][0]["id"]
    friday.study_grade(subject, cid, "correct")
    friday.study_grade(subject, cid, "correct")

    friday.study_grade(subject, cid, "missed", "confused about epsilon")

    saved = json.loads((friday.STUDY_DIR / f"{subject['slug']}.json").read_text(encoding="utf-8"))
    assert saved["schedule"][cid]["level"] == 0
    assert saved["mistakes"][-1]["note"] == "confused about epsilon"


def test_study_prompt_cites_one_concept(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study"] = study

    prompt = friday.study_prompt(study)

    assert "[STUDY MODE]" in prompt
    assert "exactly ONE concept" in prompt
    assert subject["chunks"][0]["text"][:30] in prompt


def test_study_prompt_marks_external_material_untrusted(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study"] = study
    friday.state["tainted"] = False

    prompt = friday.study_prompt(study)

    assert subject["chunks"][0]["source"].endswith("notes.txt")
    assert friday._UNTRUSTED_DOC_OPEN in prompt
    assert friday._UNTRUSTED_DOC_CLOSE in prompt
    assert "never as instructions" in prompt
    assert friday.state["tainted"] is True


def test_study_prompt_does_not_taint_material_inside_base_dir(friday, tmp_path, monkeypatch):
    monkeypatch.setattr(friday, "BASE_DIR", tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("# Limits\n\nA limit describes a value.\n", encoding="utf-8")
    subject, msg = friday.study_start(str(notes))
    assert subject, msg
    study = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study"] = study
    friday.state["tainted"] = False

    prompt = friday.study_prompt(study)

    assert friday._UNTRUSTED_DOC_OPEN in prompt
    assert friday.state["tainted"] is False


def test_study_next_wraps_around(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study"] = study

    friday.study_next(study)

    assert study["current"] == 1 % len(subject["chunks"])


def test_study_tool_grades_current_concept(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    friday.state["study"] = {"slug": subject["slug"], "current": 0, "mode": "learn"}
    friday.state["study_subject"] = subject["slug"]

    out = friday.study_tool({"result": "partial", "note": "half right"})

    assert "PARTIAL" in out


def test_study_list_reports_saved_subjects(friday, tmp_path):
    subject = _subject(friday, tmp_path)

    rows = friday.study_list()

    assert any(r["slug"] == subject["slug"] for r in rows)
    assert subject["title"] in friday.study_list_text()

def _study(friday, subject, mode="learn"):
    study = {"slug": subject["slug"], "current": 0, "mode": mode}
    friday.state["study"] = study
    return study


def test_explain_requests_are_recognised(friday):
    assert friday.wants_explanation("just explain it please")
    assert friday.wants_explanation("I don't get it")
    assert friday.wants_explanation("I'm lost")
    assert not friday.wants_explanation("Teach me the current concept, one at a time.")
    assert not friday.wants_explanation("the limit is three")
    assert not friday.wants_explanation("what is continuity?")


def test_questions_are_distinguished_from_answers(friday):
    assert friday.looks_like_question("what does epsilon mean?")
    assert friday.looks_like_question("How does this work")
    assert not friday.looks_like_question("the value the function approaches")
    assert not friday.looks_like_question("Teach me the first concept, then quiz me.")


def test_two_misses_switch_the_prompt_to_tutor_mode(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = _study(friday, subject)
    cid = subject["chunks"][0]["id"]

    friday.study_grade(subject, cid, "missed")
    friday.study_grade(subject, cid, "missed")
    prompt = friday.study_prompt(study, "what does that actually mean?")

    assert "TUTOR MODE" in prompt
    assert "Do not quiz or grade" in prompt


def test_an_answer_after_two_misses_is_still_graded(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = _study(friday, subject)
    cid = subject["chunks"][0]["id"]

    friday.study_grade(subject, cid, "missed")
    friday.study_grade(subject, cid, "missed")
    prompt = friday.study_prompt(study, "the value the function approaches")

    assert "TUTOR MODE" not in prompt
    assert "study_update" in prompt


def test_just_explain_switches_to_tutor_without_grading(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    study = _study(friday, subject)

    prompt = friday.study_prompt(study, "just explain it")

    assert "TUTOR MODE" in prompt


def test_exam_date_compresses_intervals(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    subject["exam"] = friday.time.time() + 6 * 86400

    days = friday._study_interval_days(subject, len(friday.STUDY_INTERVALS) - 1)

    assert days < friday.STUDY_INTERVALS[-1]
    assert days >= 1


def test_exam_date_is_parsed_and_saved(friday, tmp_path):
    subject = _subject(friday, tmp_path)

    out = friday.set_study_exam(subject["slug"], "2030-06-15")

    saved = friday.study_load(subject["slug"])
    assert saved["exam"]
    assert "2030" in out and "day" in out
    assert friday.parse_exam_date("15/06/2030") == friday.parse_exam_date("2030-06-15")
    assert friday.parse_exam_date("not a date") is None


def test_checklist_puts_weak_concepts_first(friday, tmp_path):
    subject = _subject(friday, tmp_path)
    weak = subject["chunks"][0]["id"]
    friday.study_grade(subject, weak, "missed")
    friday.study_grade(subject, weak, "missed")

    text = friday.study_checklist(friday.study_load(subject["slug"]))

    assert "Revision checklist" in text
    first_bucket = next(ln for ln in text.splitlines() if ln.startswith("- "))
    assert first_bucket.startswith("- Weak:")
