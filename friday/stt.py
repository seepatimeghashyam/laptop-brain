"""Local speech-to-text with faster-whisper.

Optional and lazy: nothing is imported or downloaded until the first request.
Runs on CUDA when the CUDA/cuDNN libraries are present, otherwise on CPU with
int8. Set FRIDAY_STT_DEVICE=cpu to skip the GPU attempt entirely, or =cuda to
prefer it (with a CPU fallback). FRIDAY_STT_MODEL picks the Whisper model.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.util
import os
import sys
import threading
from pathlib import Path

MAX_AUDIO_BYTES = 8 * 1024 * 1024
STT_DIR = Path(__file__).resolve().parent / "models" / "stt"
_DLL_DIRS = []
_DLLS_ADDED = False
_CUDA_OK = None

_model = None
_model_device = ""
_model_error = ""
_cuda_failed = False
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def find_local_model(root=None):
    """A pre-downloaded faster-whisper model in models/stt, if there is one."""
    root = Path(root or STT_DIR)
    if not root.is_dir():
        return None
    for d in [root] + sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / "model.bin").is_file():
            return str(d)
    return None


def model_ref():
    """Env override, then a local model folder, then the HF model id."""
    raw = (os.environ.get("FRIDAY_STT_MODEL", "") or "").strip()
    if raw:
        return raw
    return find_local_model() or "base.en"


def device_preference():
    return (os.environ.get("FRIDAY_STT_DEVICE", "") or "auto").strip().lower()


def _add_nvidia_dll_dirs():
    """Make pip-installed CUDA wheels visible to CTranslate2 on Windows."""
    global _DLLS_ADDED
    if _DLLS_ADDED or not sys.platform.startswith("win"):
        return
    _DLLS_ADDED = True
    for name in ("cublas", "cudnn", "cuda_runtime"):
        try:
            mod = __import__(f"nvidia.{name}", fromlist=["x"])
        except Exception:
            continue
        for sub in ("bin", "lib"):
            p = Path(getattr(mod, "__file__", "") or "").parent / sub
            if p.is_dir():
                try:
                    _DLL_DIRS.append(os.add_dll_directory(str(p)))
                except (AttributeError, OSError):
                    pass


def cuda_runtime_ok():
    """True only when the CUDA libraries CTranslate2 needs can actually load."""
    global _CUDA_OK
    if _CUDA_OK is not None:
        return _CUDA_OK
    _CUDA_OK = _probe_cuda()
    return _CUDA_OK


def _probe_cuda():
    if sys.platform == "darwin":
        return False
    _add_nvidia_dll_dirs()
    if sys.platform.startswith("win"):
        for name in ("cublas64_12.dll", "cublasLt64_12.dll"):
            try:
                ctypes.CDLL(name)
            except OSError:
                return False
        return True
    return bool(ctypes.util.find_library("cublas"))


def available():
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _device_plan():
    pref = device_preference()
    if pref == "cpu":
        return [("cpu", "int8")]
    gpu_ready = not _cuda_failed and cuda_runtime_ok()
    if pref in ("cuda", "gpu"):
        return ([("cuda", "float16")] if gpu_ready else []) + [("cpu", "int8")]
    # auto: use the GPU only when its runtime is present, then stay on CPU.
    return ([("cuda", "float16")] if gpu_ready else []) + [("cpu", "int8")]


def _load():
    """Load the Whisper model once. Returns (model, device); raises on failure."""
    global _model, _model_device, _model_error, _cuda_failed
    with _load_lock:
        if _model is not None:
            return _model, _model_device
        from faster_whisper import WhisperModel

        errors = []
        for device, compute in _device_plan():
            try:
                _model = WhisperModel(model_ref(), device=device, compute_type=compute)
                _model_device = device
                _model_error = ""
                return _model, _model_device
            except Exception as e:
                errors.append(f"{device}: {e}")
                if device == "cuda":
                    _cuda_failed = True
        _model_error = "; ".join(errors) or "no device"
        raise RuntimeError(_model_error)


def decode_payload(data):
    """Validate a JSON body {audio: base64, mime}. Returns (blob, mime, error)."""
    raw = data.get("audio") if isinstance(data, dict) else None
    mime = (data.get("mime") if isinstance(data, dict) else "") or ""
    raw = (raw or "").strip()
    if not raw:
        return b"", mime, "no audio"
    if "," in raw and raw.lower().startswith("data:"):
        head, raw = raw.split(",", 1)
        mime = head[5:].split(";", 1)[0] or mime
    try:
        blob = base64.b64decode(raw, validate=True)
    except Exception:
        return b"", mime, "bad audio data"
    if not blob:
        return b"", mime, "empty audio"
    if len(blob) > MAX_AUDIO_BYTES:
        return b"", mime, "audio is too long"
    return blob, mime, ""


def suffix_for(mime):
    mime = (mime or "").lower()
    if "webm" in mime:
        return ".webm"
    if "ogg" in mime:
        return ".ogg"
    if "mp4" in mime or "m4a" in mime:
        return ".m4a"
    return ".wav"


def _force_cpu():
    """A CUDA load looked fine but inference failed: drop it and stay on CPU."""
    global _model, _model_device, _cuda_failed
    with _load_lock:
        _model = None
        _model_device = ""
        _cuda_failed = True


def transcribe(path):
    """Transcribe an audio file. Returns (text, error); never raises."""
    if not available():
        return "", "speech-to-text needs faster-whisper (pip install faster-whisper)"
    text = ""
    last = ""
    for attempt in range(2):
        try:
            model, _device = _load()
            with _run_lock:
                segments, _info = model.transcribe(
                    str(path), beam_size=1, language="en", vad_filter=True)
                text = " ".join((s.text or "").strip() for s in segments).strip()
            break
        except Exception as e:
            last = str(e)
            low = last.lower()
            if attempt == 0 and any(k in low for k in
                                    ("cublas", "cudnn", "cuda", "out of memory")):
                _force_cpu()
                continue
            return "", f"transcription failed: {last}"
    if not text:
        return "", "I did not hear anything"
    return text, ""


def info():
    return {"available": available(), "model": model_ref(),
            "device": _model_device or device_preference(),
            "error": _model_error}
