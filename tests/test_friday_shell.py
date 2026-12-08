"""Cross-platform shell command construction and system info."""

import FRIDAY as F


def _no_pwsh(_name):
    return None


def _has_pwsh(name):
    return "/usr/bin/pwsh" if name == "pwsh" else None


def test_shell_argv_windows_prefers_pwsh(monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.shutil, "which", _has_pwsh)

    argv = F.shell_argv("dir")

    assert argv[0] == "/usr/bin/pwsh"
    assert "-Command" in argv
    assert argv[-1].endswith("dir")


def test_shell_argv_windows_falls_back_to_powershell(monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.shutil, "which", _no_pwsh)

    argv = F.shell_argv("dir")

    assert argv[0] == "powershell.exe"
    assert "-Command" in argv


def test_shell_argv_routes_and_without_pwsh_through_cmd(monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.shutil, "which", _no_pwsh)

    argv = F.shell_argv("cd sub && python app.py")

    assert argv == ["cmd.exe", "/d", "/s", "/c", "cd sub && python app.py"]


def test_shell_argv_keeps_and_in_powershell_when_pwsh_exists(monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.shutil, "which", _has_pwsh)

    argv = F.shell_argv("cd sub && python app.py")

    assert argv[0] == "/usr/bin/pwsh"
    assert "-Command" in argv


def test_shell_argv_uses_bash_off_windows(monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", False)

    argv = F.shell_argv("ls -la")

    assert argv == ["bash", "-lc", "ls -la"]


def test_run_command_uses_shell_argv(friday, monkeypatch):
    seen = {}

    class Proc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return Proc()

    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.shutil, "which", _no_pwsh)
    monkeypatch.setattr(F.subprocess, "run", fake_run)

    out = F.run_command("dir", force=True)

    assert seen["argv"][0] == "powershell.exe"
    assert "-Command" in seen["argv"]
    assert "ok" in out


def test_cpu_name_is_probed_once(monkeypatch):
    calls = []

    class Proc:
        stdout = "Test CPU\n"

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        return Proc()

    monkeypatch.setattr(F, "_CPU_NAME", None)
    monkeypatch.setattr(F, "IS_WINDOWS", True)
    monkeypatch.setattr(F.subprocess, "run", fake_run)

    assert F._cpu_name() == "Test CPU"
    assert F._cpu_name() == "Test CPU"
    assert len(calls) == 1


def test_system_info_does_not_shell_out_off_windows(friday, monkeypatch):
    monkeypatch.setattr(F, "IS_WINDOWS", False)

    class Proc:
        stdout = ""
        returncode = 1

    def fake_run(argv, **_kwargs):
        if argv and str(argv[0]).lower().startswith("powershell"):
            raise AssertionError("no powershell on non-Windows")
        return Proc()

    monkeypatch.setattr(F.subprocess, "run", fake_run)

    out = F.system_info()

    assert "OS:" in out
