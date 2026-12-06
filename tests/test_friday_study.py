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
