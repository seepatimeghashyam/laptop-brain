"""
FRIDAY UI - a local web face for the FRIDAY agent (the mind of this laptop).

Run:  python friday/friday_ui.py   (from the repo root)
Then open  http://127.0.0.1:8765  (it opens automatically).

What it is:
  * a reactive sphere that breathes when idle, swells with your voice, pulses when she talks
  * push-to-talk mic (local Whisper transcription) + spoken replies (offline neural voices)
  * full FRIDAY agent loop behind it: files, PowerShell, web, memory, her real body sensors
  * binds to 127.0.0.1 only; nothing leaves the machine except a web search she chooses to run
"""
import base64
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import tts_speak

import FRIDAY as F

try:
    import stt  # optional local speech-to-text (faster-whisper)
except Exception:  # pragma: no cover - missing optional dependency
    stt = None

HOST = "127.0.0.1"
PORT = 8765
HERE = Path(__file__).resolve().parent
HTML_FILE = HERE / "chat.html"
MAX_SPEAK_CHARS = 2000
DEFAULT_TTS_RATE = 175
MAX_BODY_BYTES = 20 * 1024 * 1024  # a 12 MB image becomes ~16 MB of base64

# SEC-1: a page on another site must not be able to drive the full agent.
# A random token per launch is injected into the served HTML; every /api call
# must present it, and POSTs must be same-origin JSON.
TOKEN = os.environ.get("FRIDAY_TOKEN") or secrets.token_urlsafe(24)
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
ALLOWED_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


ChatId = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4,12}$")


def chat_id_ok(cid):
    """Only ids this app creates, so an id can never become a path."""
    return bool(ChatId.match(str(cid or "")))


def same_token(got, want):
    """Constant-time compare that tolerates non-ASCII header junk instead of raising."""
    try:
        return hmac.compare_digest(str(got).encode("utf-8", "replace"),
                                   str(want).encode("utf-8", "replace"))
    except (TypeError, ValueError):
        return False


def upload_token_ok(query):
    """Uploaded images load via <img>, which cannot send headers, so the token is a query arg."""
    return same_token(parse_qs(query).get("t", [""])[0], TOKEN)


def stt_result(data):
    """Decode and transcribe one mic payload. Returns (status, json dict)."""
    if stt is None:
        return 200, {"ok": False, "error": "speech-to-text is not installed"}
    blob, mime, err = stt.decode_payload(data)
    if err:
        return 400, {"ok": False, "error": err}
    fd, path = tempfile.mkstemp(suffix=stt.suffix_for(mime))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        text, err = stt.transcribe(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return 200, {"ok": bool(text), "text": text, "error": err}


def request_ok(method, path, headers):
    """Return (ok, reason). Loopback Host, same-origin JSON POSTs, per-launch token."""
    host = (headers.get("Host") or "").strip().lower()
    if host not in ALLOWED_HOSTS:
        return False, "bad Host"
    if method == "POST":
        ctype = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return False, "Content-Type must be application/json"
        origin = (headers.get("Origin") or "").strip().lower()
        if origin and origin not in ALLOWED_ORIGINS:
            return False, "bad Origin"
    if urlparse(path).path.startswith("/api/"):
        token = headers.get("X-FRIDAY-Token") or ""
        if not same_token(token, TOKEN):
            return False, "missing or bad token"
    return True, ""

_lock = threading.Lock()
F.state["ui"] = True
STATE = {"chat_id": None, "messages": [], "summary": "",
         "last_seen": time.time(), "model_loaded": False, "unload_at": None,
         "turn": 0, "cancel_turn": None}
# Keep the model resident while the page is in use, then release the GPU.
ACTIVE_KEEP_ALIVE = os.environ.get("FRIDAY_KEEP_ALIVE", "10m")
IDLE_UNLOAD = float(os.environ.get("FRIDAY_IDLE_UNLOAD", "300"))


def should_unload(now, last, loaded):
    """Pure idle rule: only unload something that was actually loaded."""
    return bool(loaded) and (now - last) > IDLE_UNLOAD


def cancel_unload():
    """A page load or a new message cancels a pending tab-close unload."""
    STATE["unload_at"] = None


def reap(now):
    """Unload after a tab-close grace period or IDLE_UNLOAD seconds of quiet.

    Returns True when the model was released. Safe to call when nothing is loaded.
    """
    if not STATE.get("model_loaded"):
        STATE["unload_at"] = None
        return False
    at = STATE.get("unload_at")
    due = at is not None and now >= at
    if not (due or should_unload(now, STATE.get("last_seen", 0), True)):
        return False
    with _lock:
        if not STATE.get("model_loaded"):
            STATE["unload_at"] = None
            return False
        F.unload_model()
        STATE["model_loaded"] = False
        STATE["unload_at"] = None
    return True

# ---------------------------------------------------------------- TTS backend
class TTS:
    """Speak FRIDAY's replies with whichever offline voice engine is installed."""

    def __init__(self):
        self.voice = os.environ.get("FRIDAY_VOICE", "")
        self.speed = float(os.environ.get("FRIDAY_TTS_SPEED", "1.0"))
        self._voices = []
        self._neural = None
        self._neural_lock = threading.Lock()
        self.backend, self.label = self._probe()
        if self.backend == "neural":
            self.voice = "neural"
            print(f"[tts] {self.label}")
        elif self.backend == "sapi":
            self._init_sapi()
        else:
            print("[tts] no engine - replies will be text only")

    def _probe(self):
        """Decide the engine in-process: sherpa/pyttsx3 get imported here anyway."""
        try:
            requested = os.environ.get("FRIDAY_TTS_ENGINE", "")
            engine = tts_speak.pick_engine(
                requested, tts_speak._sherpa_ok(), tts_speak._model_ready(), tts_speak._sapi_ok())
            return engine, tts_speak._engine_label(engine)
        except Exception as e:
            print(f"[tts] probe failed ({e})")
        return "none", "none"

    # ---- pyttsx3 (Windows native, offline, instant) ----
    def _init_sapi(self):
        try:
            import pyttsx3
            eng = pyttsx3.init()
            self._voices = self._safe_voices(eng)
            pick = None
            for v in self._voices:
                n = (v.get("label", "") or "").lower()
                if any(k in n for k in ("zira", "aria", "jenny", "female", "samantha", "neerja")):
                    pick = v["id"]
                    break
            if pick:
                if not self.voice:
                    self.voice = pick
            label = next((v["label"] for v in self._voices if v["id"] == self.voice), None)
            print(f"[tts] pyttsx3 active: {label or self.voice or (self._voices[0]['label'] if self._voices else 'default')}")
        except Exception as e:
            print(f"[tts] pyttsx3 unavailable ({e})")
            self.backend = "none"

    @staticmethod
    def _safe_voices(engine):
        """Sapi5 voices() can throw COMError on some Windows configs; never let it crash the UI."""
        try:
            vs = engine.getProperty("voices") or []
            return [{"id": getattr(v, "id", ""), "label": getattr(v, "name", "") or getattr(v, "id", "")} for v in vs]
        except Exception as e:
            print(f"[tts] voices enumeration failed ({e})")
            return []

    def available(self):
        return self.backend != "none"

    def voices(self):
        """Return voice options for the UI (cached at startup)."""
        if self.backend == "neural":
            return [{"id": "neural", "label": self.label}]
        return list(self._voices[:8])

    @staticmethod
    def _clean(text):
        """Strip markdown/code noise so speech sounds natural."""
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        text = re.sub(r"`([^`]*)`", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"(?m)^\s*[-*]\s+", "", text)
        text = re.sub(r"https?://\S+", " ", text)
        text = re.sub(r"[*_#>~|]+", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()[:MAX_SPEAK_CHARS]

    def _neural_audio(self, text):
        """Render in-process so the 8 s model load is paid only once per launch."""
        with self._neural_lock:
            if self._neural is None:
                self._neural = tts_speak.build_neural()
            audio = self._neural.generate(text, sid=0, speed=float(self.speed or 1.0))
        return tts_speak.samples_to_wav(audio)

    def speak(self, text):
        """Return (audio_bytes, mime) or None if no TTS."""
        text = self._clean(text or "")
        if not text or not self.available():
            return None
        if self.backend == "neural":
            try:
                data = self._neural_audio(text)
                if data:
                    return data, "audio/wav"
                print("[tts] neural voice produced no audio")
            except Exception as e:
                print(f"[tts] neural engine failed ({e})")
            return None
        # SAPI/pyttsx3 is not thread-safe: keep it in a separate process.
        try:
            cmd = [sys.executable, str(HERE / "tts_speak.py"), text]
            if self.voice:
                cmd.append(self.voice)
            cmd.append(str(int(DEFAULT_TTS_RATE * self.speed)))
            p = subprocess.run(cmd, capture_output=True, check=False, timeout=90)
            if p.stdout:
                return p.stdout, "audio/wav"
            err = (p.stderr or b"").decode("utf-8", errors="replace").strip()
            if err:
                print(f"[tts] subprocess: {err[:200]}")
        except Exception as e:
            print(f"[tts] subprocess failed ({e})")
        return None


if os.environ.get("FRIDAY_NO_TTS"):
    class _NoTTS:
        voice = ""
        def available(self):
            return False
        def voices(self):
            return []
        def speak(self, text):
            return None
    TTS_ENGINE = _NoTTS()
else:
    TTS_ENGINE = TTS()


def prewarm_voice():
    """Load the neural voice and Whisper once in the background at startup."""
    if getattr(TTS_ENGINE, "backend", "none") == "neural":
        try:
            TTS_ENGINE._neural_audio("Hello.")
            print("[tts] neural voice warm")
        except Exception as e:
            print(f"[tts] prewarm failed ({e})")
    if stt is not None:
        try:
            if stt.available():
                stt._load()
                print("[stt] speech model warm")
        except Exception as e:
            print(f"[stt] prewarm failed ({e})")


if (not os.environ.get("FRIDAY_NO_TTS")
        and not os.environ.get("FRIDAY_NO_PREWARM")
        and (TTS_ENGINE.available() or stt is not None)):
    threading.Thread(target=prewarm_voice, daemon=True).start()


_TRACE_MARKER_RX = re.compile(r"<<<[^>]*>>>")


def trace_line(result, limit=200):
    """One clean line for the UI: no untrusted delimiters, no newlines."""
    text = _TRACE_MARKER_RX.sub(" ", str(result or ""))
    return " ".join(text.split())[:limit]


def run_turn(user_text, on_delta=None, on_status=None, image=None, image_label="",
             is_cancelled=None):
    """One full agent turn, reusing FRIDAY's tools + prompt. Returns (reply, trace).

    on_delta, when given, receives text as the model produces it (used by the
    streaming UI endpoint). on_status announces slow work such as a web lookup.
    Without on_delta the turn still streams from Ollama, just without forwarding
    the tokens anywhere. image names a saved attachment from /api/upload.
    """
    # Work on a copy so a failed turn never leaves a half-written conversation behind.
    # Compact first: the browser UI otherwise grows until the context overflows (F-2).
    F.state["tainted"] = False
    tools_on = bool(F.state.get("tools", True))
    image = (image or "").strip()
    if not image and tools_on:
        image, image_label, err = F.auto_image_for(
            user_text, lambda: on_status and on_status("looking at your screen..."))
        if err:
            if on_status:
                on_status(err)
            image = ""
    if tools_on and on_status and F.AUTO_WEB and F.needs_web(user_text):
        on_status("searching the web...")
    if tools_on:
        F.auto_web_context(user_text)
    msgs, summary = F.compact_with(list(STATE["messages"]), STATE.get("summary", ""))
    prior_answer = F.last_assistant_text(msgs)
    entry = {"role": "user", "content": user_text}
    if image:
        entry["image"] = image
        entry["image_name"] = image_label or image
        F.state["tainted"] = True
    msgs.append(entry)
    trace, final_text, seen = [], "", {}
    turn_chars = 0
    streamed = [False]
    nudges = []
    if F.is_continuation(user_text) and F.promises_action(prior_answer):
        nudges.append("[PROGRESS] The user approved the action you promised last turn. "
                      "Call the tool now instead of describing the plan again.")
    nudged_repeat = nudged_plan = nudged_read = 0
    read_happened = False

    def push(chunk):
        if on_delta and chunk:
            streamed[0] = True
            on_delta(chunk)

    for round_no in range(F.MAX_TOOL_ROUNDS):
        if round_no and streamed[0]:
            on_delta("\n\n")
        parts, native = [], []
        printer = F.LivePrinter(emit=push) if on_delta else None
        sys_text = F.system_prompt()
        ctx = F.context_message(msgs, F.state.get("study"), summary)
        if not tools_on:
            ctx = {"role": "system", "content": ctx["content"] +
                   "\n\n[TOOLS OFF] Laptop tools are switched off for this chat. Answer from "
                   "the conversation and your own knowledge. If the request needs a file, the "
                   "screen, the web, or a command, say which tool you would need and that it is "
                   "off - never pretend you ran it."}
        if nudges:
            ctx = {"role": "system", "content": ctx["content"] + "\n\n" + "\n".join(nudges)}
        call_msgs = F.fit_for_call(msgs, sys_text, ctx["content"])
        for chunk in F.chat_stream(
            model=F.state["model"],
            messages=([{"role": "system", "content": sys_text}]
                      + call_msgs + [ctx]),
            tools=F.TOOLS if tools_on else None,
            keep_alive=ACTIVE_KEEP_ALIVE,
            options={"num_ctx": F.state["ctx"], "temperature": F.TEMPERATURE,
                     "num_predict": F.MAX_REPLY_TOKENS},
        ):
            if is_cancelled and is_cancelled():
                # The person pressed Stop: keep no part of this turn.
                return "", trace
            m = chunk.message
            STATE["model_loaded"] = True
            if m.content:
                parts.append(m.content)
                if printer:
                    printer.feed(m.content)
            native.extend(m.tool_calls or [])
            if getattr(chunk, "prompt_eval_count", None):
                F.state["prompt_tokens"] = chunk.prompt_eval_count
                F.state["usage_estimated"] = False
            if getattr(chunk, "eval_count", None):
                F.state["eval_tokens"] = chunk.eval_count
        if printer:
            printer.finish()
        text = "".join(parts).strip()
        # Some models leak the tool result back into the visible text.
        text = re.sub(r"<tool_response>.*?(?:</tool_response>|$)", "", text, flags=re.DOTALL).strip()
        calls = [(tc.function.name, F.norm_args(tc.function.arguments)) for tc in native]
        if not calls:
            calls, text = F.extract_tool_calls(text)
        if not tools_on:
            calls = []          # never run a tool the person switched off
        if not calls:
            if (tools_on and F.asked_for_contents(user_text) and not read_happened
                    and nudged_read < 1):
                nudged_read += 1
                nudges.append("[PROGRESS] You answered without reading anything. "
                              "A filename is not its contents: call read_file on each file "
                              "that matters, then base your summary only on the text it "
                              "returns. If a file truly cannot be read, say so instead of "
                              "guessing what it holds.")
                continue
            if tools_on and F.is_plan_only(text) and nudged_plan < 1:
                nudged_plan += 1
                nudges.append("[PROGRESS] You described an action but did not call a tool. "
                              "Do it now, or answer with what you already have. Do not repeat the plan.")
                continue
            if F.similar_reply(text, prior_answer) and nudged_repeat < 1:
                nudged_repeat += 1
                nudges.append(F.REPEAT_NUDGE)
                continue
        entry = {"role": "assistant", "content": "" if calls else text}
        if calls:
            entry["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
        msgs.append(entry)
        final_text = text
        if not calls:
            break
        for name, args in calls:
            sig = (name, json.dumps(args, sort_keys=True, default=str))
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] >= 2:
                result = "You already ran that exact call. Use the result above and try something different."
            else:
                result = F.label_result(name, args, F.call_tool(name, args))
                result, turn_chars = F.trim_tool_output(result, turn_chars)
                if name in F.CONTENT_TOOLS:
                    read_happened = True
            first = next((ln for ln in str(result).splitlines() if ln.strip()), "")
            trace.append({"tool": name, "result": trace_line(first)})
            msgs.append({"role": "tool", "tool_name": name, "content": str(result)})
    if is_cancelled and is_cancelled():
        return "", trace
    STATE["messages"] = msgs
    STATE["summary"] = summary
    F.state["summary"] = summary
    persist_chat()
    return final_text or "(I hit my tool limit without a final answer.)", trace


def open_chat(cid=None):
    """Load a saved chat into the live state, or start a fresh one."""
    chat = F.load_chat(cid) if cid else None
    if not chat:
        chat = F.new_chat()
    STATE["chat_id"] = chat["id"]
    STATE["messages"] = list(chat.get("messages") or [])
    STATE["summary"] = chat.get("summary") or ""
    F.state["summary"] = STATE["summary"]
    # The header reports context use immediately; Ollama corrects it on the next turn.
    F.state["prompt_tokens"] = F.est(F.system_prompt()) + sum(
        F.msg_tokens(m) for m in STATE["messages"])
    F.state["eval_tokens"] = 0
    F.state["usage_estimated"] = True
    return chat


def open_fresh_chat():
    """Start clean on open without accumulating empty chats on every restart."""
    for row in F.list_saved_chats():
        chat = F.load_chat(row["id"])
        if chat is not None and not chat.get("messages"):
            return open_chat(chat["id"])
    return open_chat(None)


def current_chat():
    if not STATE.get("chat_id"):
        return open_chat()
    chat = F.load_chat(STATE["chat_id"]) or {"id": STATE["chat_id"], "title": "New chat"}
    chat["messages"] = STATE["messages"]
    chat["summary"] = STATE["summary"]
    return chat


def persist_chat():
    cid = STATE.get("chat_id")
    if not cid:
        return None
    chat = F.load_chat(cid)
    if chat is None:
        # The conversation was deleted while this turn ran: do not recreate it.
        return None
    chat["messages"] = STATE["messages"]
    chat["summary"] = STATE["summary"]
    if chat.get("title") in (None, "", "New chat"):
        chat["title"] = F.auto_title(chat["messages"])
    return F.save_chat(chat)


def reset():
    return open_chat(None)


def sse_event(obj):
    """Encode one Server-Sent Event frame."""
    return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")


class DeltaSink:
    """Forward text as SSE frames, and stop quietly once the browser goes away."""

    def __init__(self, handler):
        self.handler = handler
        self.alive = True

    def __call__(self, text):
        if not self.alive or not text:
            return
        try:
            self.handler.event({"type": "delta", "text": text})
        except OSError:
            # Broken pipe / reset: let the turn finish and persist without a reader.
            self.alive = False

    def status(self, text):
        if not self.alive or not text:
            return
        try:
            self.handler.event({"type": "status", "text": text})
        except OSError:
            self.alive = False


def context_usage():
    """How full the context window is, in the shape both the UI and the page want."""
    used = int(F.state.get("prompt_tokens") or 0)
    ctx = int(F.state.get("ctx") or 0)
    percent = round(min(100.0, used * 100.0 / ctx), 1) if ctx else 0.0
    return {"prompt_tokens": used, "ctx": ctx, "percent": percent,
            "eval_tokens": int(F.state.get("eval_tokens") or 0),
            "estimated": bool(F.state.get("usage_estimated"))}


def state_payload():
    chat = current_chat()
    return json.dumps({
        "name": F.NAME, "model": F.state["model"], "ctx": F.state["ctx"],
        "body": F.body_status(), "tts": TTS_ENGINE.available(),
        "voices": TTS_ENGINE.voices(), "current_voice": TTS_ENGINE.voice,
        "stt": stt.info() if stt else {"available": False},
        "model_loaded": bool(STATE.get("model_loaded")),
        "tools": bool(F.state.get("tools", True)),
        "chat": {"id": chat["id"], "title": chat.get("title") or "New chat"},
        "study": F.state.get("study"),
        "usage": context_usage(),
    })


def _html_with_token(path):
    html = path.read_text(encoding="utf-8")
    snippet = f"<script>window.FRIDAY_TOKEN={json.dumps(TOKEN)};</script>"
    if "</head>" in html:
        return html.replace("</head>", snippet + "\n</head>", 1)
    return snippet + html


SECURITY_HEADERS = (
    ("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'"),
    ("X-Frame-Options", "DENY"),
)


def _add_security_headers(handler):
    for name, value in SECURITY_HEADERS:
        handler.send_header(name, value)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        _add_security_headers(self)
        self.end_headers()
        self.wfile.write(data)

    def begin_stream(self):
        """Start an SSE response. HTTP/1.0 close delimits the body (no length)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        _add_security_headers(self)
        self.end_headers()

    def event(self, obj):
        self.wfile.write(sse_event(obj))
        self.wfile.flush()

    def do_GET(self):
        ok, why = request_ok("GET", self.path, self.headers)
        if not ok:
            self._send(403, why, "text/plain; charset=utf-8")
            return
        STATE["last_seen"] = time.time()
        route = urlparse(self.path).path
        if route in ("/", "/index.html", "/chat"):
            cancel_unload()
        if route in ("/", "/index.html", "/chat"):
            try:
                self._send(200, _html_with_token(HTML_FILE), "text/html; charset=utf-8")
            except Exception as e:
                self._send(500, f"Missing chat.html: {e}", "text/plain; charset=utf-8")
        elif route == "/api/state":
            self._send(200, state_payload())
        elif route == "/api/models":
            self._send(200, json.dumps({
                "models": F.list_models(), "current": F.state["model"]}))
        elif route == "/api/chats":
            self._send(200, json.dumps({
                "chats": F.list_saved_chats(),
                "current": STATE.get("chat_id"),
            }))
        elif route == "/api/chat/current":
            chat = current_chat()
            self._send(200, json.dumps({"chat": chat}))
        elif route.startswith("/uploads/"):
            # <img> cannot send the auth header, so the token rides in the query.
            name = unquote(route[len("/uploads/"):])
            if not upload_token_ok(urlparse(self.path).query):
                self._send(403, "missing or bad token", "text/plain; charset=utf-8")
                return
            blob = F.image_bytes(name)
            if not blob:
                self._send(404, "not found", "text/plain; charset=utf-8")
            else:
                ext = Path(name).suffix.lower()
                mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".webp": "image/webp", ".gif": "image/gif",
                        ".bmp": "image/bmp"}.get(ext, "application/octet-stream")
                self._send(200, blob, mime)
        elif route == "/api/study/list":
            study = F.state.get("study")
            self._send(200, json.dumps({
                "subjects": F.study_list(),
                "active": study,
                "status": F.study_status(study),
            }))
        elif route == "/api/speak":
            # GET ?text=...  -> returns WAV audio
            qs = parse_qs(urlparse(self.path).query)
            text = (qs.get("text", [""])[0] or "").strip()
            out = TTS_ENGINE.speak(text)
            if out is None:
                self._send(204, "", "audio/wav")
                return
            audio, mime = out
            self._send(200, audio, mime)
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        ok, why = request_ok("POST", self.path, self.headers)
        if not ok:
            code = 415 if "Content-Type" in why else 403
            self._send(code, why, "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send(413, "request body too large", "text/plain; charset=utf-8")
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except Exception:
            data = {}
        route = urlparse(self.path).path
        STATE["last_seen"] = time.time()
        if route == "/api/chat":
            cancel_unload()
            text = (data.get("text") or "").strip()
            image = (data.get("image") or "").strip()
            image_label = (data.get("image_name") or "").strip()
            if image and not F.image_bytes(image):
                image = ""
            if not text and image:
                text = "What is in this image? Be specific and only describe what is visible."
            if data.get("stream"):
                self.begin_stream()
                sink = DeltaSink(self)
                try:
                    if not text:
                        self.event({"type": "done", "reply": "", "trace": [],
                                    "body": F.body_status()})
                        return
                    with _lock:
                        STATE["turn"] = STATE.get("turn", 0) + 1
                        this_turn = STATE["turn"]
                        reply, trace = run_turn(
                            text, on_delta=sink, on_status=sink.status,
                            image=image, image_label=image_label,
                            is_cancelled=lambda: STATE.get("cancel_turn") == this_turn)
                        chat = current_chat()
                    self.event({
                        "type": "done", "reply": reply, "trace": trace, "body": F.body_status(),
                        "usage": context_usage(),
                        "chat": {"id": chat["id"], "title": chat.get("title") or "New chat"},
                    })
                except OSError:
                    pass
                except Exception as e:
                    try:
                        self.event({"type": "error", "text": str(e)})
                    except OSError:
                        pass
                return
            if not text:
                self._send(200, json.dumps({"reply": "", "trace": [], "body": F.body_status(),
                                            "usage": context_usage()}))
                return
            with _lock:
                try:
                    reply, trace = run_turn(text, image=image, image_label=image_label)
                except Exception as e:
                    reply, trace = f"My brain slipped: {e}", []
                chat = current_chat()
            self._send(200, json.dumps({
                "reply": reply, "trace": trace, "body": F.body_status(),
                "usage": context_usage(),
                "chat": {"id": chat["id"], "title": chat.get("title") or "New chat"},
            }))
        elif route == "/api/speak":
            text = (data.get("text") or "").strip()
            voice = data.get("voice")
            if voice:
                TTS_ENGINE.voice = voice
            out = TTS_ENGINE.speak(text)
            if out is None:
                self._send(204, "", "audio/wav")
                return
            audio, mime = out
            self._send(200, audio, mime)
        elif route == "/api/stt":
            code, payload = stt_result(data)
            self._send(code, json.dumps(payload))
        elif route == "/api/upload":
            name = (data.get("name") or "upload.png").strip()
            raw = (data.get("data") or "").strip()
            if "," in raw and raw.lower().startswith("data:"):
                raw = raw.split(",", 1)[1]
            try:
                blob = base64.b64decode(raw, validate=True)
            except Exception:
                self._send(400, json.dumps({"ok": False, "error": "bad image data"}))
                return
            if not blob:
                self._send(400, json.dumps({"ok": False, "error": "empty image"}))
                return
            if len(blob) > F.MAX_IMAGE_BYTES:
                self._send(413, json.dumps({
                    "ok": False,
                    "error": f"image is larger than {F.MAX_IMAGE_BYTES // 2**20} MB"}))
                return
            if Path(name).suffix.lower() not in F.IMAGE_EXTS:
                name = (Path(name).stem or "upload") + ".png"
            try:
                fname = F.save_attachment(blob, name)
            except ValueError as e:
                self._send(400, json.dumps({"ok": False, "error": str(e)}))
                return
            self._send(200, json.dumps({"ok": True, "name": fname, "label": Path(name).name,
                                        "url": f"/uploads/{fname}?t={TOKEN}"}))
        elif route == "/api/screen":
            name, label, err = F.attach_screen()
            self._send(200 if name else 500, json.dumps({
                "ok": bool(name), "name": name, "label": label,
                "url": f"/uploads/{name}?t={TOKEN}" if name else "",
                "error": err}))
        elif route == "/api/model":
            name = (data.get("model") or "").strip()
            installed = {m["name"] for m in F.list_models()}
            if name not in installed:
                self._send(400, "that model is not installed", "text/plain; charset=utf-8")
                return
            with _lock:
                F.state["model"] = name
            self._send(200, json.dumps({"ok": True, "model": name}))
        elif route == "/api/stop":
            # The turn is still inside _lock, so mark the running turn instead
            # of waiting for it; run_turn drops its partial output.
            STATE["cancel_turn"] = STATE.get("turn")
            self._send(200, json.dumps({"ok": True}))
        elif route == "/api/settings":
            if "tools" in data:
                F.state["tools"] = bool(data.get("tools"))
            self._send(200, json.dumps({"ok": True,
                                        "tools": bool(F.state.get("tools", True))}))
        elif route == "/api/reset":
            with _lock:
                chat = reset()
            self._send(200, json.dumps({"ok": True, "chat": {"id": chat["id"],
                                                             "title": chat.get("title")}}))
        elif route == "/api/chats/new":
            with _lock:
                chat = open_chat(None)
            self._send(200, json.dumps({"chat": chat}))
        elif route == "/api/chats/open":
            cid = (data.get("id") or "").strip()
            if not chat_id_ok(cid):
                self._send(400, "bad chat id", "text/plain; charset=utf-8")
                return
            with _lock:
                chat = open_chat(cid)
            self._send(200, json.dumps({"chat": chat}))
        elif route == "/api/chats/delete":
            cid = (data.get("id") or "").strip()
            if not chat_id_ok(cid):
                self._send(400, "bad chat id", "text/plain; charset=utf-8")
                return
            # Serialize with a running turn, then move off the deleted chat so
            # persist_chat() cannot recreate the file it just removed.
            with _lock:
                ok = F.delete_chat(cid)
                if cid == STATE.get("chat_id"):
                    open_chat(None)
            self._send(200, json.dumps({"ok": ok}))
        elif route == "/api/chats/rename":
            cid = (data.get("id") or "").strip()
            if not chat_id_ok(cid):
                self._send(400, "bad chat id", "text/plain; charset=utf-8")
                return
            chat = F.rename_chat(cid, data.get("title") or "")
            self._send(200, json.dumps({"chat": chat}))
        elif route == "/api/study/start":
            path = (data.get("path") or "").strip()
            exam = (data.get("exam") or "").strip()
            subject, msg = F.study_start(path, exam or None)
            if subject:
                with _lock:
                    F.state["study"] = {"slug": subject["slug"], "current": 0, "mode": "learn"}
                    F.state["study_subject"] = subject["slug"]
            self._send(200, json.dumps({
                "ok": bool(subject), "message": msg,
                "status": F.study_status(F.state.get("study")),
            }))
        elif route == "/api/study/exam":
            with _lock:
                msg = F.set_study_exam((F.state.get("study") or {}).get("slug"),
                                       data.get("exam") or "")
            self._send(200, json.dumps({"message": msg,
                                        "status": F.study_status(F.state.get("study"))}))
        elif route == "/api/study/open":
            slug = (data.get("slug") or "").strip()
            subject = F.study_load(slug)
            if not subject:
                matches = [r for r in F.study_list()
                           if r["slug"].startswith(slug) or slug.lower() in r["title"].lower()]
                subject = F.study_load(matches[0]["slug"]) if matches else None
            if subject:
                with _lock:
                    F.state["study"] = {"slug": subject["slug"], "current": 0, "mode": "learn"}
                    F.state["study_subject"] = subject["slug"]
            self._send(200, json.dumps({
                "ok": bool(subject),
                "message": f"Opened {subject['title']}" if subject else f"No subject '{slug}'.",
                "status": F.study_status(F.state.get("study")),
            }))
        elif route == "/api/study/next":
            with _lock:
                msg = F.study_next(F.state.get("study"))
            self._send(200, json.dumps({"message": msg,
                                        "status": F.study_status(F.state.get("study"))}))
        elif route == "/api/study/review":
            with _lock:
                msg = F.study_review(F.state.get("study"))
            self._send(200, json.dumps({"message": msg,
                                        "status": F.study_status(F.state.get("study"))}))
        elif route == "/api/study/checklist":
            study = F.state.get("study") or {}
            subject = F.study_load(study.get("slug")) if study.get("slug") else None
            self._send(200, json.dumps({
                "message": F.study_checklist(subject) if subject else "No active subject.",
                "status": F.study_status(F.state.get("study"))}))
        elif route == "/api/study/grade":
            with _lock:
                msg = F.study_grade_current(F.state.get("study"),
                                            data.get("result") or "partial",
                                            data.get("note") or "")
            self._send(200, json.dumps({"message": msg,
                                        "status": F.study_status(F.state.get("study"))}))
        elif route == "/api/study/off":
            with _lock:
                F.state["study"] = None
                F.state["study_subject"] = None
            self._send(200, json.dumps({"ok": True, "status": "Study mode off."}))
        elif route == "/api/unload":
            try:
                grace = float(data.get("grace") or 0)
            except (TypeError, ValueError):
                grace = 0
            with _lock:
                if grace > 0 and STATE.get("model_loaded"):
                    STATE["unload_at"] = time.time() + grace
                    pending = True
                else:
                    F.unload_model()
                    STATE["model_loaded"] = False
                    STATE["unload_at"] = None
                    pending = False
            self._send(200, json.dumps({"ok": True, "pending": pending}))
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass


def watch_idle(stop):
    """Release the GPU once the UI is quiet or a closed tab's grace period ends."""
    while not stop.wait(5.0):
        if reap(time.time()):
            print("[body] released the GPU")


def main():
    F.read_memory()
    try:
        removed = F.prune_uploads()
        if removed:
            print(f"[uploads] pruned {removed} old attachment(s)")
    except Exception as e:
        print(f"[uploads] cleanup skipped: {e}")
    open_fresh_chat()
    url = f"http://{HOST}:{PORT}/"
    print(f"{F.NAME} UI: {url}")
    print(f"Model {F.state['model']} | ctx {F.state['ctx']} | 'Ctrl+C' to stop")
    if TTS_ENGINE.available():
        print(f"[tts] voice: {TTS_ENGINE.voice}")
    else:
        print("[tts] no engine - replies will be text only")
    if not os.environ.get("FRIDAY_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    stop = threading.Event()
    threading.Thread(target=watch_idle, args=(stop,), daemon=True).start()
    try:
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
