"""Both agents must start fast: the 3 s ollama import waits for the first turn."""

import os
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_agents_import_without_ollama(tmp_path):
    marker = tmp_path / "loaded.txt"
    code = (
        "import sys\n"
        "import FRIDAY, JARVIS\n"
        f"open(r'{marker}', 'w').write(str('ollama' in sys.modules))\n"
    )
    env = os.environ.copy()
    parts = [str(ROOT / "friday"), str(ROOT / "jarvis")]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)

    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True,
                   capture_output=True, text=True, timeout=180)

    assert marker.read_text() == "False"


def test_lazy_client_connects_on_first_use(monkeypatch):
    import FRIDAY

    made, calls = [], []

    class Fake:
        def chat(self, **kw):
            calls.append(kw)
            return "ok"

    monkeypatch.setitem(sys.modules, "ollama",
                        types.SimpleNamespace(Client=lambda host: made.append(host) or Fake()))

    c = FRIDAY._LazyClient("http://localhost:11434")

    assert c._inner is None
    assert c.chat(model="m") == "ok"
    assert made == ["http://localhost:11434"]
    assert calls == [{"model": "m"}]


def test_ollama_errors_always_includes_type_error(monkeypatch):
    import FRIDAY

    monkeypatch.setattr(FRIDAY, "_OLLAMA_ERRORS", None)
    monkeypatch.setitem(sys.modules, "ollama",
                        types.SimpleNamespace(ResponseError=RuntimeError))

    assert FRIDAY.ollama_errors() == (RuntimeError, TypeError)
