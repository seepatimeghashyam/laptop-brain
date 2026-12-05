#!/usr/bin/env python3
"""
FRIDAY TTS helper - runs as a separate process to avoid COM threading issues
with pyttsx3/Sapi5 inside the threaded HTTP server.

Usage:
    python tts_speak.py "text to speak" [voice_id] [rate]

Writes WAV to stdout.
"""
import io
import sys
import wave
import tempfile
import os

def main():
    text = sys.argv[1] if len(sys.argv) > 1 else ""
    voice_id = sys.argv[2] if len(sys.argv) > 2 else None
    rate = int(sys.argv[3]) if len(sys.argv) > 3 else 175

    if not text:
        sys.exit(1)

    import pyttsx3
    eng = pyttsx3.init()
    if voice_id:
        try:
            eng.setProperty("voice", voice_id)
        except Exception:
            pass
    eng.setProperty("rate", rate)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        eng.save_to_file(text, tmp_path)
        eng.runAndWait()
        data = open(tmp_path, "rb").read()
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


if __name__ == "__main__":
    main()
