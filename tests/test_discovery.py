"""UX-1/2/3/4/5/7/8: paths with spaces, map/index noise, search fallback, caching."""


def test_path_with_spaces_is_found(jarvis, tmp_path, monkeypatch):
    target = tmp_path / "Documents" / "2nd year" / "3rd sem" / "MATHS"
    target.mkdir(parents=True)
    monkeypatch.setattr(jarvis, "_path_bases", lambda: [tmp_path])

    found = jarvis.find_path_in("open Documents/2nd year/3rd sem/MATHS please")

    assert found == target.resolve()


def test_bare_path_is_recognized(jarvis, tmp_path, monkeypatch):
    target = tmp_path / "Documents" / "2nd year" / "3rd sem" / "MATHS"
    target.mkdir(parents=True)
    monkeypatch.setattr(jarvis, "_path_bases", lambda: [tmp_path])

    assert jarvis._is_bare_path("Documents/2nd year/3rd sem/MATHS", target.resolve())


def test_project_map_skips_lockfiles(jarvis, tmp_path):
    (tmp_path / "app.py").write_text("def main():\n    pass\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text('{"lock": true}', encoding="utf-8")
    jarvis.state["root"] = tmp_path

    out = jarvis.project_map(".")

    assert "app.py" in out
    assert "package-lock" not in out


def test_search_query_drops_filler_words(jarvis):
    q = jarvis._search_query("what is the latest GTA 6 news please")
    assert "GTA" in q and "6" in q
    assert "latest" not in q.lower()


def test_npm_test_command_is_detected(jarvis, tmp_path, monkeypatch):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "echo ok"}}', encoding="utf-8")
    jarvis.state["root"] = tmp_path
    monkeypatch.setattr(jarvis.shutil, "which", lambda name: "npm" if name == "npm" else None)

    assert jarvis.test_command() == ["npm", "test", "--silent"]


def test_volatile_state_is_cached(jarvis, monkeypatch):
    calls = {"n": 0}

    def fake_memory():
        calls["n"] += 1
        return ""

    monkeypatch.setattr(jarvis, "read_memory", fake_memory)
    jarvis._VOLATILE_CACHE.update(key=None, t=0.0, text="")
    jarvis.volatile_state()
    jarvis.volatile_state()

    assert calls["n"] == 1


def test_notes_folder_does_not_get_jarvis_dir(jarvis, tmp_path):
    notes = tmp_path / "MATHS"
    notes.mkdir()
    (notes / "unit1.txt").write_text("notes", encoding="utf-8")

    jarvis.set_root(str(notes), init=True)

    assert not (notes / ".jarvis").exists()


def test_code_folder_gets_jarvis_dir(jarvis, tmp_path):
    code = tmp_path / "project"
    code.mkdir()
    (code / "app.py").write_text("x = 1\n", encoding="utf-8")

    jarvis.set_root(str(code), init=True)

    assert (code / ".jarvis").exists()
