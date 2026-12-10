"""TTS engine selection: neural when configured, SAPI otherwise, never a crash."""

import io
import json
import sys
import threading
import wave
from types import SimpleNamespace

import pytest

import friday_ui as ui
import tts_speak


@pytest.mark.parametrize("requested,sherpa,model,sapi,expected", [
    ("neural", True, True, True, "neural"),
    ("neural", False, True, True, "sapi"),
    ("sapi", True, True, True, "sapi"),
    ("sapi", True, True, False, "neural"),
    ("", True, True, True, "neural"),
    ("", False, True, True, "sapi"),
    ("", True, False, True, "sapi"),
    ("", False, False, False, "none"),
])
def test_pick_engine(requested, sherpa, model, sapi, expected):
    assert tts_speak.pick_engine(requested, sherpa, model, sapi) == expected


def test_probe_prints_one_json_line(monkeypatch, capsys):
    monkeypatch.setattr(tts_speak, "_sherpa_ok", lambda: False)
    monkeypatch.setattr(tts_speak, "_model_ready", lambda: False)
    monkeypatch.setattr(tts_speak, "_sapi_ok", lambda: True)

    tts_speak.probe("")

    out = capsys.readouterr().out.strip()
    assert json.loads(out)["engine"] == "sapi"


def test_server_probe_is_in_process(monkeypatch):
    """Probing must not spawn a second Python: sherpa is imported here anyway."""
    monkeypatch.setattr(ui.tts_speak, "pick_engine", lambda *a: "neural")
    monkeypatch.setattr(ui.tts_speak, "_engine_label", lambda _e: "Neural voice (v.onnx)")

    def no_spawn(*_a, **_k):
        raise AssertionError("_probe must not spawn a subprocess")

    monkeypatch.setattr(ui.subprocess, "run", no_spawn)

    engine, label = ui.TTS.__new__(ui.TTS)._probe()

    assert engine == "neural" and "v.onnx" in label


def test_server_probe_falls_back_when_the_backend_raises(monkeypatch):
    def boom(*_a):
        raise RuntimeError("sherpa broke")

    monkeypatch.setattr(ui.tts_speak, "pick_engine", boom)

    assert ui.TTS.__new__(ui.TTS)._probe() == ("none", "none")


def test_neural_speak_keeps_one_warm_engine(monkeypatch):
    built, seen = [], []

    class FakeAudio:
        samples = [0.0, 0.5]
        sample_rate = 22050

    class FakeEngine:
        def __init__(self):
            built.append(1)

        def generate(self, text, sid=0, speed=1.0):
            seen.append((text, sid, speed))
            return FakeAudio()

    monkeypatch.setattr(ui.tts_speak, "build_neural", lambda: FakeEngine())
    tts = ui.TTS.__new__(ui.TTS)
    tts.backend, tts.voice, tts.speed, tts.label = "neural", "neural", 1.0, "x"
    tts._neural, tts._neural_lock = None, threading.Lock()

    first, mime = tts.speak("hello *world*")
    tts.speak("again")

    assert first.startswith(b"RIFF") and mime == "audio/wav"
    assert len(built) == 1
    assert seen[0][0] == "hello world"
    assert seen[1][0] == "again"


def test_prewarm_voice_loads_tts_then_stt(monkeypatch):
    calls = []
    monkeypatch.setattr(ui, "TTS_ENGINE", SimpleNamespace(
        backend="neural", _neural_audio=lambda text: calls.append("tts")))
    monkeypatch.setattr(ui, "stt", SimpleNamespace(
        available=lambda: True, _load=lambda: calls.append("stt")))

    ui.prewarm_voice()

    assert calls == ["tts", "stt"]


def test_sapi_speak_passes_voice_and_rate(monkeypatch):
    seen = {}

    class _Done:
        stdout = b"RIFFyyyy"

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return _Done()

    monkeypatch.setattr(ui.subprocess, "run", run)
    tts = ui.TTS.__new__(ui.TTS)
    tts.backend, tts.voice, tts.speed = "sapi", "voice-id", 1.2

    assert tts.speak("hi")[0] == b"RIFFyyyy"
    assert seen["cmd"][-2:] == ["voice-id", "210"]


def test_find_piper_discovers_a_voice_folder(tmp_path, monkeypatch):
    voice = tmp_path / "vits-piper-x"
    voice.mkdir()
    (voice / "x.onnx").write_bytes(b"x")
    (voice / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (voice / "espeak-ng-data").mkdir()
    (tmp_path / "lexicon-en-us.txt").write_text("x || x\n", encoding="utf-8")
    monkeypatch.setattr(tts_speak, "VOICE_DIR", tmp_path)
    monkeypatch.delenv("FRIDAY_TTS_MODEL", raising=False)

    cfg = tts_speak._model_config()

    assert cfg["model"].name == "x.onnx"
    assert cfg["tokens"].endswith("tokens.txt")
    assert cfg["data_dir"].endswith("espeak-ng-data")
    assert cfg["lexicon"].endswith("lexicon-en-us.txt")
    assert tts_speak._model_ready() is True


def test_env_model_overrides_voice_folder(tmp_path, monkeypatch):
    found = tmp_path / "auto"
    found.mkdir()
    (found / "auto.onnx").write_bytes(b"x")
    (found / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    explicit = tmp_path / "explicit.onnx"
    explicit.write_bytes(b"y")
    monkeypatch.setattr(tts_speak, "VOICE_DIR", tmp_path)
    monkeypatch.setenv("FRIDAY_TTS_MODEL", str(explicit))

    cfg = tts_speak._model_config()

    assert cfg["model"] == explicit


def test_missing_env_model_is_not_ready(monkeypatch, tmp_path):
    monkeypatch.setenv("FRIDAY_TTS_MODEL", str(tmp_path / "nope.onnx"))

    assert tts_speak._model_config() is None
    assert tts_speak._model_ready() is False


def test_neural_render_writes_mono_16bit_wav(monkeypatch, tmp_path):
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"x")
    monkeypatch.setenv("FRIDAY_TTS_MODEL", str(model))
    monkeypatch.setenv("FRIDAY_TTS_TOKENS", "tokens.txt")
    seen = {}

    class FakeVits:
        def __init__(self, **kw):
            seen["vits"] = kw

    class FakeModel:
        def __init__(self, vits=None, **kw):
            seen["model"] = kw

    class FakeCfg:
        def __init__(self, model=None, **kw):
            seen["cfg"] = kw

    class FakeAudio:
        samples = [0.0, 0.5, -0.5]
        sample_rate = 22050

    class FakeTts:
        def __init__(self, cfg):
            seen["tts"] = cfg

        def generate(self, text, sid=0, speed=1.0):
            seen["gen"] = (text, sid, speed)
            return FakeAudio()

    fake = type("FakeSherpa", (), {
        "OfflineTtsConfig": FakeCfg,
        "OfflineTtsModelConfig": FakeModel,
        "OfflineTtsVitsModelConfig": FakeVits,
        "OfflineTts": FakeTts,
    })
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)

    data = tts_speak._neural_wav("hello", 1.0)

    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 22050)
        assert w.getnframes() == 3
    assert seen["vits"]["tokens"] == "tokens.txt"
    assert "lexicon" in seen["vits"]
    assert seen["gen"] == ("hello", 0, 1.0)
