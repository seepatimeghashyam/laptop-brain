"""SEC-1: the local UI must not be drivable by a random web page."""

import io

import friday_ui as ui

HOST = {"Host": "127.0.0.1:8765"}


def test_rejects_non_loopback_host():
    ok, why = ui.request_ok("GET", "/", {"Host": "evil.example"})
    assert not ok and "Host" in why


def test_api_requires_token():
    ok, _ = ui.request_ok("GET", "/api/state", HOST)
    assert not ok
    ok, _ = ui.request_ok("GET", "/api/state", {**HOST, "X-FRIDAY-Token": ui.TOKEN})
    assert ok


def test_post_requires_json_content_type():
    ok, why = ui.request_ok("POST", "/api/chat", {
        **HOST, "X-FRIDAY-Token": ui.TOKEN, "Content-Type": "text/plain",
    })
    assert not ok and "Content-Type" in why


def test_post_rejects_cross_origin():
    ok, why = ui.request_ok("POST", "/api/chat", {
        **HOST, "X-FRIDAY-Token": ui.TOKEN, "Content-Type": "application/json",
        "Origin": "https://evil.example",
    })
    assert not ok and "Origin" in why


def test_post_same_origin_with_token_is_allowed():
    ok, _ = ui.request_ok("POST", "/api/chat", {
        **HOST, "X-FRIDAY-Token": ui.TOKEN, "Content-Type": "application/json",
        "Origin": "http://127.0.0.1:8765",
    })
    assert ok


def test_html_gets_the_token(tmp_path):
    p = tmp_path / "page.html"
    p.write_text("<html><head></head><body></body></html>", encoding="utf-8")
    out = ui._html_with_token(p)
    assert ui.TOKEN in out
    assert out.index("FRIDAY_TOKEN") < out.index("</head>")


def test_uploaded_images_need_the_launch_token():
    assert ui.upload_token_ok("t=" + ui.TOKEN)
    assert not ui.upload_token_ok("t=wrong")
    assert not ui.upload_token_ok("")


def test_uploads_are_outside_the_header_auth_route():
    # <img src> cannot set X-FRIDAY-Token; the handler checks the query instead.
    ok, _ = ui.request_ok("GET", "/uploads/x.png?t=" + ui.TOKEN, HOST)
    assert ok


class _HeaderRecorder:
    def __init__(self):
        self.headers = []
        self.wfile = io.BytesIO()

    def send_response(self, _code):
        pass

    def send_header(self, name, value):
        self.headers.append((name, value))

    def end_headers(self):
        pass


def test_normal_responses_carry_csp_and_frame_protection():
    rec = _HeaderRecorder()

    ui.Handler._send(rec, 200, "ok")

    headers = dict(rec.headers)
    assert headers["Content-Security-Policy"] == "frame-ancestors 'none'; base-uri 'none'"
    assert headers["X-Frame-Options"] == "DENY"


def test_streaming_responses_carry_csp_and_frame_protection():
    rec = _HeaderRecorder()

    ui.Handler.begin_stream(rec)

    headers = dict(rec.headers)
    assert headers["Content-Security-Policy"] == "frame-ancestors 'none'; base-uri 'none'"
    assert headers["X-Frame-Options"] == "DENY"

