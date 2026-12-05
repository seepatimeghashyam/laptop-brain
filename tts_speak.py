#!/usr/bin/env python3
"""
FRIDAY TTS helper - runs as a separate process to avoid COM threading issues
with pyttsx3/Sapi5 inside the threaded HTTP server.

Usage:
    python tts_speak.py "text to speak" [voice_id] [rate]

Writes WAV audio to stdout.
"""
import os
import sys
import tempfile


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else ""
    voice_id = sys.argv[2] if len(sys.argv) > 2 else None
    rate = int(sys.argv[3]) if len(sys.argv) > 3 else 175

    if not text.strip():
        sys.exit(2)

    try:
        import pyttsx3
    except ImportError:
        print("pyttsx3 is not installed (pip install pyttsx3)", file=sys.stderr)
        sys.exit(3)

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
            data = fh.read()
        if not data:
            print("TTS produced no audio", file=sys.stderr)
            sys.exit(4)
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
