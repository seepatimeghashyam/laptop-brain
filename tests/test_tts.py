"""TTS engine selection: neural when configured, SAPI otherwise, never a crash."""

import io
import json
import sys
import wave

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


def test_server_probe_reads_the_last_json_line(monkeypatch):
    class _Done:
        stdout = b'starting\n{"engine": "neural", "label": "Neural voice (v.onnx)"}\n'

    monkeypatch.setattr(ui.subprocess, "run", lambda *a, **k: _Done())

    engine, label = ui.TTS.__new__(ui.TTS)._probe()

    assert engine == "neural" and "v.onnx" in label


def test_neural_speak_passes_the_engine_flag(monkeypatch):
    seen = {}

    class _Done:
        stdout = b"RIFFxxxx"

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return _Done()

    monkeypatch.setattr(ui.subprocess, "run", run)
    tts = ui.TTS.__new__(ui.TTS)
    tts.backend, tts.voice, tts.speed, tts.label = "neural", "neural", 1.0, "x"

    audio, mime = tts.speak("hello *world*")

    assert audio == b"RIFFxxxx" and mime == "audio/wav"
    assert seen["cmd"][-3:] == ["--engine", "neural", "hello world"]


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
    assert seen["gen"] == ("hello", 0, 1.0)
