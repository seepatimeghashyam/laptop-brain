"""Local speech-to-text: payload validation, device choice, fake-model transcription."""

import base64
import sys
from types import SimpleNamespace

import pytest

import friday_ui as ui
import stt


def test_decode_payload_accepts_base64_and_mime():
    blob = b"RIFFfakewav"
    data = {"audio": base64.b64encode(blob).decode(), "mime": "audio/webm"}

    got, mime, err = stt.decode_payload(data)

    assert got == blob and mime == "audio/webm" and err == ""


def test_decode_payload_strips_a_data_url():
    blob = b"abc"
    data = {"audio": "data:audio/wav;base64," + base64.b64encode(blob).decode()}

    got, mime, err = stt.decode_payload(data)

    assert got == blob and mime == "audio/wav" and err == ""


@pytest.mark.parametrize("data,needle", [
    ({}, "no audio"),
    ({"audio": "%%%not-base64%%%"}, "bad audio data"),
    ({"audio": "data:audio/wav;base64,"}, "empty audio"),
])
def test_decode_payload_rejects_bad_input(data, needle):
    _, _, err = stt.decode_payload(data)
    assert needle in err


def test_decode_payload_enforces_the_size_cap(monkeypatch):
    monkeypatch.setattr(stt, "MAX_AUDIO_BYTES", 4)
    data = {"audio": base64.b64encode(b"12345").decode()}

    _, _, err = stt.decode_payload(data)

    assert "too long" in err


@pytest.mark.parametrize("mime,suffix", [
    ("audio/webm;codecs=opus", ".webm"),
    ("audio/ogg", ".ogg"),
    ("audio/wav", ".wav"),
    ("", ".wav"),
])
def test_suffix_for(mime, suffix):
    assert stt.suffix_for(mime) == suffix


def test_device_plan_honours_cpu_and_cuda(monkeypatch):
    monkeypatch.setattr(stt, "cuda_runtime_ok", lambda: True)
    monkeypatch.setenv("FRIDAY_STT_DEVICE", "cpu")
    assert stt._device_plan() == [("cpu", "int8")]

    monkeypatch.setenv("FRIDAY_STT_DEVICE", "cuda")
    assert stt._device_plan()[0] == ("cuda", "float16")
    assert stt._device_plan()[-1] == ("cpu", "int8")

    monkeypatch.delenv("FRIDAY_STT_DEVICE", raising=False)
    assert stt._device_plan()[0] == ("cuda", "float16")
    assert stt._device_plan()[-1] == ("cpu", "int8")


def test_cuda_probe_is_cached(monkeypatch):
    monkeypatch.setattr(stt, "_CUDA_OK", None)
    monkeypatch.setattr(stt, "_DLLS_ADDED", False)
    monkeypatch.setattr(stt.sys, "platform", "win32")
    calls = []
    monkeypatch.setattr(stt.ctypes, "CDLL", lambda name: calls.append(name))

    assert stt.cuda_runtime_ok() is True
    assert stt.cuda_runtime_ok() is True
    assert calls == ["cublas64_12.dll", "cublasLt64_12.dll"]


def test_cuda_probe_caches_a_missing_runtime(monkeypatch):
    monkeypatch.setattr(stt, "_CUDA_OK", None)
    monkeypatch.setattr(stt, "_DLLS_ADDED", False)
    monkeypatch.setattr(stt.sys, "platform", "win32")

    def boom(name):
        raise OSError(name)

    monkeypatch.setattr(stt.ctypes, "CDLL", boom)

    assert stt.cuda_runtime_ok() is False
    assert stt._CUDA_OK is False


def test_auto_stays_on_cpu_without_a_cuda_runtime(monkeypatch):
    monkeypatch.delenv("FRIDAY_STT_DEVICE", raising=False)
    monkeypatch.setattr(stt, "_cuda_failed", False)
    monkeypatch.setattr(stt, "cuda_runtime_ok", lambda: False)

    assert stt._device_plan() == [("cpu", "int8")]


def test_force_cpu_drops_the_gpu_model(monkeypatch):
    monkeypatch.setattr(stt, "_model", object())
    monkeypatch.setattr(stt, "_model_device", "cuda")
    monkeypatch.setattr(stt, "_cuda_failed", False)
    monkeypatch.setattr(stt, "cuda_runtime_ok", lambda: True)

    stt._force_cpu()

    assert stt._model is None and stt._model_device == ""
    assert stt._cuda_failed is True
    assert stt._device_plan() == [("cpu", "int8")]


def test_auto_skips_cuda_after_it_fails_once(monkeypatch):
    monkeypatch.setattr(stt, "_cuda_failed", True)
    monkeypatch.delenv("FRIDAY_STT_DEVICE", raising=False)

    assert stt._device_plan() == [("cpu", "int8")]


def test_local_model_folder_is_preferred(tmp_path, monkeypatch):
    d = tmp_path / "base.en"
    d.mkdir()
    (d / "model.bin").write_bytes(b"x")
    monkeypatch.setattr(stt, "STT_DIR", tmp_path)
    monkeypatch.delenv("FRIDAY_STT_MODEL", raising=False)

    assert stt.find_local_model() == str(d)
    assert stt.model_ref() == str(d)


def test_env_model_beats_the_local_folder(tmp_path, monkeypatch):
    d = tmp_path / "base.en"
    d.mkdir()
    (d / "model.bin").write_bytes(b"x")
    monkeypatch.setattr(stt, "STT_DIR", tmp_path)
    monkeypatch.setenv("FRIDAY_STT_MODEL", "small.en")

    assert stt.model_ref() == "small.en"


def test_no_local_model_falls_back_to_the_hf_id(tmp_path, monkeypatch):
    monkeypatch.setattr(stt, "STT_DIR", tmp_path / "missing")
    monkeypatch.delenv("FRIDAY_STT_MODEL", raising=False)

    assert stt.find_local_model() is None
    assert stt.model_ref() == "base.en"


def test_available_is_false_without_faster_whisper(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    assert stt.available() is False
    text, err = stt.transcribe("x.wav")
    assert text == "" and "faster-whisper" in err


def test_transcribe_joins_segments_and_uses_fast_options(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.calls = []

        def transcribe(self, path, **kw):
            self.calls.append((path, kw))
            return iter([SimpleNamespace(text=" hello "), SimpleNamespace(text="world")]), None

    model = FakeModel()
    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(stt, "_load", lambda: (model, "cpu"))

    text, err = stt.transcribe("clip.webm")

    assert (text, err) == ("hello world", "")
    assert model.calls[0][0] == "clip.webm"
    assert model.calls[0][1]["beam_size"] == 1
    assert model.calls[0][1]["vad_filter"] is True


def test_transcribe_reports_silence(monkeypatch):
    class FakeModel:
        def transcribe(self, path, **kw):
            return iter([]), None

    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(stt, "_load", lambda: (FakeModel(), "cpu"))

    text, err = stt.transcribe("clip.webm")

    assert text == "" and "did not hear" in err


def test_transcribe_retries_on_cpu_when_cuda_inference_fails(monkeypatch):
    class BadModel:
        def transcribe(self, path, **kw):
            raise RuntimeError("Library cublas64_12.dll is not found")

    class GoodModel:
        def transcribe(self, path, **kw):
            return iter([SimpleNamespace(text="hello there")]), None

    loads = []

    def fake_load():
        loads.append(1)
        return (BadModel(), "cuda") if len(loads) == 1 else (GoodModel(), "cpu")

    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(stt, "_load", fake_load)
    monkeypatch.setattr(stt, "_model", None)
    monkeypatch.setattr(stt, "_cuda_failed", False)

    text, err = stt.transcribe("clip.webm")

    assert (text, err) == ("hello there", "")
    assert len(loads) == 2
    assert stt._cuda_failed is True


def test_transcribe_never_raises_on_engine_error(monkeypatch):
    class FakeModel:
        def transcribe(self, path, **kw):
            raise RuntimeError("decoder exploded")

    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(stt, "_load", lambda: (FakeModel(), "cpu"))

    text, err = stt.transcribe("clip.webm")

    assert text == "" and "decoder exploded" in err


def test_stt_result_reports_a_missing_engine(monkeypatch):
    monkeypatch.setattr(ui, "stt", None)

    code, payload = ui.stt_result({})

    assert code == 200 and payload["ok"] is False
    assert "not installed" in payload["error"]


def test_stt_result_rejects_bad_payload(monkeypatch):
    fake = SimpleNamespace(
        decode_payload=lambda data: (b"", "", "bad audio data"),
        suffix_for=lambda mime: ".wav",
        transcribe=lambda path: ("", "unused"),
    )
    monkeypatch.setattr(ui, "stt", fake)

    code, payload = ui.stt_result({"audio": "x"})

    assert code == 400 and payload["error"] == "bad audio data"


def test_stt_result_writes_a_temp_file_and_returns_text(monkeypatch, tmp_path):
    seen = {}

    def transcribe(path):
        seen["path"] = path
        seen["exists"] = __import__("pathlib").Path(path).is_file()
        seen["bytes"] = __import__("pathlib").Path(path).read_bytes()
        return "turn on the lights", ""

    fake = SimpleNamespace(
        decode_payload=lambda data: (b"audio-bytes", "audio/webm", ""),
        suffix_for=lambda mime: ".webm",
        transcribe=transcribe,
    )
    monkeypatch.setattr(ui, "stt", fake)

    code, payload = ui.stt_result({"audio": "unused"})

    assert code == 200 and payload == {"ok": True, "text": "turn on the lights", "error": ""}
    assert seen["exists"] and seen["bytes"] == b"audio-bytes"
    assert seen["path"].endswith(".webm")
