"""SEC-3/SEC-4: auto-commit must never sweep up the user's uncommitted work."""

import subprocess


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)


def _init_repo(tmp_path):
    _git(tmp_path, "init")
    f = tmp_path / "a.txt"
    f.write_text("one\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "init")
    return f


def test_auto_commit_refuses_already_dirty_file(jarvis, tmp_path):
    f = _init_repo(tmp_path)
    f.write_text("user's own edit\n", encoding="utf-8")
    jarvis.state.update(root=tmp_path, auto_commit=True, edited=["a.txt"], task="test")
    jarvis.state["dirty_before"] = jarvis.git_dirty_paths()

    out = jarvis.auto_commit()

    assert out.startswith("skipped auto-commit")
    log = _git(tmp_path, "log", "--oneline").stdout
    assert log.count("\n") == 1, "no jarvis commit should have been created"


def test_auto_commit_commits_a_clean_edit(jarvis, tmp_path):
    f = _init_repo(tmp_path)
    jarvis.state.update(root=tmp_path, auto_commit=True, edited=["a.txt"], task="test")
    jarvis.state["dirty_before"] = set()
    f.write_text("agent edit\n", encoding="utf-8")

    out = jarvis.auto_commit()

    assert out.startswith("jarvis:")
    log = _git(tmp_path, "log", "--oneline").stdout
    assert log.count("\n") == 2


def test_auto_commit_is_off_by_default(jarvis):
    assert jarvis.AUTO_COMMIT is False
    assert jarvis.state["auto_commit"] is False


def test_is_elevated_returns_bool(jarvis):
    assert isinstance(jarvis.is_elevated(), bool)
