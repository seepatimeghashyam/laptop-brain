#!/usr/bin/env python3
"""
FRIDAY TTS helper - runs as a separate process so a stuck voice engine can
never block the HTTP server (and so Sapi5 COM stays on one thread).

Usage:
    python tts_speak.py "text to speak" [voice_id] [rate]
    python tts_speak.py --engine neural "text to speak"
    python tts_speak.py --probe

Write WAV audio to stdout. `--probe` prints one JSON line instead.

Engine choice:
    1. `--engine neural` or FRIDAY_TTS_ENGINE=neural, when sherpa-onnx is
       installed and FRIDAY_TTS_MODEL points at a VITS/Piper .onnx file.
    2. `--engine sapi` or FRIDAY_TTS_ENGINE=sapi, using pyttsx3.
    3. Automatic: neural if configured, otherwise sapi.
Optional model settings: FRIDAY_TTS_TOKENS, FRIDAY_TTS_DATA_DIR,
FRIDAY_TTS_LEXICON, FRIDAY_TTS_SPEED.
"""
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

DEFAULT_RATE = 175


def _model_path():
    raw = os.environ.get("FRIDAY_TTS_MODEL", "").strip()
    return Path(raw) if raw else None


def _model_ready():
    p = _model_path()
    return bool(p and p.is_file())


def _sherpa_ok():
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except Exception:
        return False


def _sapi_ok():
    try:
        import pyttsx3  # noqa: F401
        return True
    except Exception:
        return False


def pick_engine(requested="", sherpa_ok=False, model_ok=False, sapi_ok=False):
    """Choose a voice engine. Explicit requests win only when they can work."""
    requested = (requested or "").strip().lower()
    neural = bool(sherpa_ok and model_ok)
    if requested == "neural" and neural:
        return "neural"
    if requested == "sapi" and sapi_ok:
        return "sapi"
    if neural:
        return "neural"
    if sapi_ok:
        return "sapi"
    return "none"


def _engine_label(engine):
    if engine == "neural":
        return f"Neural voice ({_model_path().name})"
    if engine == "sapi":
        return "Windows SAPI voice"
    return "none"


def probe(requested=""):
    engine = pick_engine(requested, _sherpa_ok(), _model_ready(), _sapi_ok())
    print(json.dumps({"engine": engine, "label": _engine_label(engine)}))
    return 0


def _write_wav(samples, sample_rate):
    data = bytearray()
    for s in samples:
        v = int(max(-1.0, min(1.0, float(s))) * 32767.0)
        data += int(v).to_bytes(2, byteorder="little", signed=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        path = fh.name
    try:
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes(bytes(data))
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _neural_wav(text, speed):
    """Render with sherpa-onnx's VITS path (works for Piper-style voices)."""
    import sherpa_onnx

    model = _model_path()
    tokens = os.environ.get("FRIDAY_TTS_TOKENS", "")
    data_dir = os.environ.get("FRIDAY_TTS_DATA_DIR", "")
    lexicon = os.environ.get("FRIDAY_TTS_LEXICON", "")
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model),
                tokens=tokens,
                data_dir=data_dir,
                lexicon=lexicon,
            ),
            num_threads=2,
            debug=False,
            provider="cpu",
        ),
        max_num_sentences=2,
    )
    tts = sherpa_onnx.OfflineTts(cfg)
    audio = tts.generate(text, sid=0, speed=float(speed or 1.0))
    samples = getattr(audio, "samples", None)
    if not samples:
        return None
    return _write_wav(samples, getattr(audio, "sample_rate", 22050))


def _sapi_wav(text, voice_id, rate):
    import pyttsx3

    eng = pyttsx3.init()
    if voice_id:
        try:
            eng.setProperty("voice", voice_id)
        except Exception:
            pass
    eng.setProperty("rate", rate)

    fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        eng.save_to_file(text, tmp_path)
        eng.runAndWait()
        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def main():
    args = list(sys.argv[1:])
    requested = os.environ.get("FRIDAY_TTS_ENGINE", "")
    if "--engine" in args:
        i = args.index("--engine")
        requested = args[i + 1] if i + 1 < len(args) else ""
        del args[i:i + 2]

    if "--probe" in args:
        sys.exit(probe(requested))

    text = args[0] if args else ""
    voice_id = args[1] if len(args) > 1 else None
    rate = int(args[2]) if len(args) > 2 else DEFAULT_RATE

    if not text.strip():
        sys.exit(2)

    speed = float(os.environ.get("FRIDAY_TTS_SPEED", "1.0") or 1.0)
    engine = pick_engine(requested, _sherpa_ok(), _model_ready(), _sapi_ok())
    if engine == "none":
        print("no TTS engine available (pip install pyttsx3, or set "
              "FRIDAY_TTS_MODEL with sherpa-onnx)", file=sys.stderr)
        sys.exit(3)

    try:
        data = _neural_wav(text, speed) if engine == "neural" else _sapi_wav(text, voice_id, rate)
    except Exception as e:
        print(f"{engine} TTS failed: {e}", file=sys.stderr)
        sys.exit(3)
    if not data:
        print("TTS produced no audio", file=sys.stderr)
        sys.exit(4)

    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
