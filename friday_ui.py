"""
FRIDAY Orb UI - a local web face for the FRIDAY agent (the mind of this laptop).

Run:  python friday_ui.py
Then open  http://127.0.0.1:8765  (it opens automatically).

What it is:
  * a reactive sphere that breathes when idle, swells with your voice, pulses when she talks
  * push-to-talk mic (browser speech recognition) + spoken replies (offline OS voices)
  * full FRIDAY agent loop behind it: files, PowerShell, web, memory, her real body sensors
  * binds to 127.0.0.1 only; nothing leaves the machine except a web search she chooses to run
"""
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import FRIDAY as F

HOST = "127.0.0.1"
PORT = 8765
HERE = Path(__file__).resolve().parent
HTML_FILE = HERE / "friday_ui.html"

_lock = threading.Lock()
STATE = {"messages": []}


def run_turn(user_text):
    """One full agent turn, reusing FRIDAY's tools + prompt. Returns (reply, trace)."""
    msgs = STATE["messages"]
    msgs.append({"role": "user", "content": user_text})
    trace, final_text, seen = [], "", {}
    for _ in range(F.MAX_TOOL_ROUNDS):
        r = F.chat_once(
            model=F.state["model"],
            messages=[{"role": "system", "content": F.system_prompt()}] + msgs,
            tools=F.TOOLS, keep_alive=F.KEEP_ALIVE,
            options={"num_ctx": F.state["ctx"], "temperature": F.TEMPERATURE},
        )
        m = r.message
        text = (m.content or "").strip()
        calls = [(tc.function.name, F.norm_args(tc.function.arguments)) for tc in (m.tool_calls or [])]
        if not calls:
            calls, text = F.extract_tool_calls(text)
        text = re.sub(r"<tool_response>.*?(?:</tool_response>|$)", "", text, flags=re.S).strip()
        entry = {"role": "assistant", "content": text}
        if calls:
            entry["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
        msgs.append(entry)
        final_text = text
        if not calls:
            break
        for name, args in calls:
            sig = (name, json.dumps(args, sort_keys=True, default=str))
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] > 2:
                result = "You already ran that twice. Stop looping and answer with what you have."
            else:
                result = F.call_tool(name, args)
            first = next((ln for ln in str(result).splitlines() if ln.strip()), "")
            trace.append({"tool": name, "result": first[:200]})
            msgs.append({"role": "tool", "tool_name": name, "content": str(result)})
    STATE["messages"] = msgs
    return final_text, trace


def reset():
    STATE["messages"] = []
    F.state["summary"] = ""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            try:
                self._send(200, HTML_FILE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            except Exception as e:
                self._send(500, f"Missing friday_ui.html: {e}", "text/plain; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, json.dumps({
                "name": F.NAME, "model": F.state["model"], "ctx": F.state["ctx"],
                "body": F.body_status(),
            }))
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except Exception:
            data = {}
        if self.path == "/api/chat":
            text = (data.get("text") or "").strip()
            if not text:
                self._send(200, json.dumps({"reply": "", "trace": [], "body": F.body_status()}))
                return
            with _lock:
                try:
                    reply, trace = run_turn(text)
                except Exception as e:
                    reply, trace = f"My brain slipped: {e}", []
            self._send(200, json.dumps({"reply": reply, "trace": trace, "body": F.body_status()}))
        elif self.path == "/api/reset":
            with _lock:
                reset()
            self._send(200, json.dumps({"ok": True}))
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass


def main():
    F.read_memory()
    url = f"http://{HOST}:{PORT}/"
    print(f"{F.NAME} orb UI: {url}")
    print(f"Model {F.state['model']} | ctx {F.state['ctx']} | 'Ctrl+C' to stop")
    if not os.environ.get("FRIDAY_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
