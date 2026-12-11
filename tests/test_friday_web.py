"""Web retrieval: Bing parsing, result formatting, and automatic search."""

import base64

import pytest


def _wrap(url):
    raw = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    return f"https://www.bing.com/ck/a?!&&p=abc&u=a1{raw}"

BING_PAGE = f"""
<ol id="b_results">
<li class="b_algo" data-id iid=SERP.1><h2><a href="{_wrap('https://www.python.org/downloads/')}">
Python <strong>Downloads</strong></a></h2>
<div class="b_caption"><p class="b_lineclamp4">Download the latest Python release for Windows.</p></div></li>
<li class="b_algo"><h2><a href="https://docs.python.org/3/whatsnew/">What's New</a></h2>
<p>Release notes and changes.</p></li>
</ol>
"""


def test_bing_redirect_is_unwrapped():
    import FRIDAY as F

    assert F._bing_url(_wrap("https://www.python.org/downloads/")) == "https://www.python.org/downloads/"
    assert F._bing_url("https://example.com/x") == "https://example.com/x"


def test_parse_bing_returns_titles_urls_and_snippets():
    import FRIDAY as F

    items = F._parse_bing(BING_PAGE)

    assert len(items) == 2
    assert items[0]["title"] == "Python Downloads"
    assert items[0]["url"] == "https://www.python.org/downloads/"
    assert "latest Python release" in items[0]["snippet"]
    assert items[1]["url"] == "https://docs.python.org/3/whatsnew/"


def test_format_results_dedupes_domains_and_limits():
    import FRIDAY as F

    items = [
        {"title": "a", "url": "https://one.example/a", "snippet": "s"},
        {"title": "b", "url": "https://one.example/b", "snippet": "s"},
        {"title": "c", "url": "https://one.example/c", "snippet": "s"},
        {"title": "d", "url": "https://two.example/d", "date": "2 days ago"},
        {"title": "bad", "url": "javascript:void(0)"},
    ]

    out = F._format_results(items, limit=3)

    assert out.count("one.example") == 2
    assert "two.example" in out and "2 days ago" in out
    assert "javascript" not in out


@pytest.mark.parametrize("text,expected", [
    ("what is the latest Python release", True),
    ("RTX 5090 price", True),
    ("who won the match yesterday", True),
    ("search the web for a good monitor", True),
    ("what's the weather like", True),
    ("is Python 3.14 out yet", True),
    ("who is the CEO of OpenAI", True),
    ("current prime minister of India", True),
    ("how much is a PS5 Pro", True),
    ("add retry to fetch()", False),
    ("how do I center a div", False),
    ("update the config file", False),
    ("hello", False),
    ("", False),
])
def test_needs_web(text, expected):
    import FRIDAY as F

    assert F.needs_web(text) is expected


@pytest.mark.parametrize("text", [
    "explain the cost of a hash collision",
    "the cost of living in 2020",
    "what is a good score in bowling",
    "the score was 3 to 2",
    "summarize the news article I pasted",
    "list the years in this file",
    "what is 2 + 2",
    "how many countries are in the EU",
    "explain the difference between TCP and UDP",
])
def test_needs_web_ignores_bare_cost_score_news_and_years(text):
    import FRIDAY as F

    assert F.needs_web(text) is False


@pytest.mark.parametrize("text", [
    "how much does a PS5 Pro cost",
    "what's the score of the game",
    "any breaking news",
    "today's news headlines",
])
def test_needs_web_keeps_time_sensitive_phrasings(text):
    import FRIDAY as F

    assert F.needs_web(text) is True


def test_web_search_uses_yahoo_first(monkeypatch):
    import FRIDAY as F

    monkeypatch.setattr(F, "_search_yahoo", lambda q: [{"title": "Something specific", "url": "https://ok.example", "snippet": "specific"}])
    monkeypatch.setattr(F, "_search_bing", lambda q: (_ for _ in ()).throw(AssertionError("no fallback")))
    monkeypatch.setattr(F, "_search_ddg", lambda q: [])

    out = F.web_search("something specific")

    assert "https://ok.example" in out and "1. Something specific" in out


def test_web_search_falls_back_when_yahoo_is_empty(monkeypatch):
    import FRIDAY as F

    monkeypatch.setattr(F, "_search_yahoo", lambda q: [])
    monkeypatch.setattr(F, "_search_bing", lambda q: [])
    monkeypatch.setattr(F, "_search_ddg", lambda q: [{"title": "Something", "url": "https://ddg.example", "snippet": ""}])

    assert "https://ddg.example" in F.web_search("something")


def test_relevance_drops_a_news_homepage_for_a_gpu_query():
    import FRIDAY as F

    junk = [{"title": "Breaking News, Latest News and Videos | CNN", "url": "https://cnn.com/"},
            {"title": "Home | RTX Corporation", "url": "https://www.rtx.com/"}]
    good = [{"title": "RTX 5090 price: $7,000 new", "url": "https://videocardprices.com/rtx-5090/",
             "snippet": "RTX 5090 price checked in December."}]

    kept = F._relevant(junk + good, "RTX 5090 price")

    assert [r["url"] for r in kept] == ["https://videocardprices.com/rtx-5090/"]


def test_relevance_requires_all_model_numbers():
    import FRIDAY as F

    items = [{"title": "Python 3.14 release notes", "url": "https://python.org/3.14"},
             {"title": "Python downloads", "url": "https://python.org/downloads"}]

    kept = F._relevant(items, "Python 3.14 release date")

    assert kept == items[:1]


def test_strip_filler_makes_a_statement_query():
    import FRIDAY as F

    assert F._strip_filler("who is the CEO of OpenAI?") == "CEO OpenAI"
    assert F._strip_filler("current prime minister of India") == "prime minister India"


def test_core_query_keeps_the_model_number():
    import FRIDAY as F

    assert F._core_query("geforce RTX 5090 price") == "5090 price"
    assert F._core_query("who won the 2026 FIFA World Cup") == ""


def test_short_title_cuts_run_together_yahoo_titles():
    import FRIDAY as F

    assert F._short_title(
        "Narendra Modi - WikipediaPrime Minister of India - WikipediaList of Prime Ministers",
        "https://en.wikipedia.org/wiki/Narendra_Modi") == "Narendra Modi - Wikipedia"
    assert F._short_title(
        "Download Python | Python.orgStatus of Python versionsPython 3.15",
        "https://www.python.org/downloads/") == "Download Python"
    assert F._short_title("Short title", "https://example.com/x") == "Short title"


def test_short_title_truncates_a_long_unbranded_title():
    import FRIDAY as F

    out = F._short_title("word " * 40, "https://example.com/x")

    assert len(out) <= 111 and out.endswith("…")


def test_web_search_stops_when_its_time_budget_is_gone(monkeypatch):
    import FRIDAY as F

    calls = []
    monkeypatch.setattr(F, "_search_yahoo", lambda q: calls.append(q) or [])
    monkeypatch.setattr(F, "_search_bing", lambda q: calls.append(q) or [])
    monkeypatch.setattr(F, "_search_ddg", lambda q: calls.append(q) or [])
    monkeypatch.setattr(F.time, "time", lambda: 1000.0)
    monkeypatch.setattr(F, "WEB_BUDGET", -1)

    out = F.web_search("anything at all")

    assert "nothing relevant" in out
    assert calls == []


def test_empty_search_is_reported_as_a_failure_not_as_absence(monkeypatch):
    import FRIDAY as F

    monkeypatch.setattr(F, "_search_yahoo", lambda q: [])
    monkeypatch.setattr(F, "_search_bing", lambda q: [])
    monkeypatch.setattr(F, "_search_ddg", lambda q: [])

    out = F.web_search("did the ceremony happen")

    assert "nothing relevant" in out
    assert "not proof" in out and "failed search" in out


def test_web_search_retries_with_a_simpler_query(monkeypatch):
    import FRIDAY as F

    seen = []

    def fake_bing(q):
        seen.append(q)
        if q == "5090 price":
            return [{"title": "RTX 5090 price", "url": "https://shop.example/5090", "snippet": "price"}]
        return [{"title": "Home | RTX Corporation", "url": "https://www.rtx.com/"}]

    monkeypatch.setattr(F, "_search_yahoo", lambda q: [])
    monkeypatch.setattr(F, "_search_bing", fake_bing)
    monkeypatch.setattr(F, "_search_ddg", lambda q: [])

    out = F.web_search("geforce RTX 5090 price")

    assert "https://shop.example/5090" in out
    assert "5090 price" in seen
    assert "rtx.com" not in out


def test_web_query_drops_formatting_instructions():
    import FRIDAY as F

    q = ("What is the latest Python release and when did it come out? "
         "Two sentences max, cite the URL.")

    assert F._web_query(q) == "What is the latest Python release and when did it come out?"


def test_auto_web_searches_with_the_clean_question(friday, monkeypatch):
    calls = []

    def fake_search(query):
        calls.append(query)
        return "1. Result\nhttps://source.example"

    monkeypatch.setattr(friday, "AUTO_WEB", True)
    monkeypatch.setattr(friday, "web_search", fake_search)

    friday.auto_web_context("What is the latest Python release? Cite the URL.")

    assert calls == ["What is the latest Python release?"]


def test_auto_web_wraps_results_and_caches(friday, monkeypatch):
    calls = []

    def fake_search(query):
        calls.append(query)
        return "1. Result\nhttps://source.example"

    monkeypatch.setattr(friday, "AUTO_WEB", True)
    monkeypatch.setattr(friday, "web_search", fake_search)

    first = friday.auto_web_context("latest Python release")
    second = friday.auto_web_context("latest Python release")

    assert first == second
    assert first.startswith("[WEB NOW")
    assert "https://source.example" in first
    assert len(calls) == 1
    assert friday.state["tainted"] is True


def test_auto_web_cache_hit_taints_a_new_turn(friday, monkeypatch):
    calls = []

    def fake_search(query):
        calls.append(query)
        return "1. Result\nhttps://source.example"

    monkeypatch.setattr(friday, "AUTO_WEB", True)
    monkeypatch.setattr(friday, "web_search", fake_search)
    monkeypatch.setattr(friday, "_WEB_CACHE", {"key": None, "text": "", "at": 0.0})

    first = friday.auto_web_context("latest Python release")
    assert first.startswith("[WEB NOW")
    assert friday.state["tainted"] is True

    # A new turn resets taint before the cached context is injected again.
    friday.state["tainted"] = False
    second = friday.auto_web_context("latest Python release")

    assert second == first
    assert len(calls) == 1
    assert friday.state["tainted"] is True


def test_auto_web_is_off_on_request(friday, monkeypatch):
    monkeypatch.setattr(friday, "AUTO_WEB", False)
    monkeypatch.setattr(friday, "web_search", lambda q: (_ for _ in ()).throw(AssertionError("no search")))

    assert friday.auto_web_context("latest Python release") == ""


@pytest.mark.parametrize("url", [
    "http://localhost/",
    "http://localhost.localdomain/",
    "http://127.0.0.1/",
    "http://127.1.2.3/",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data",
    "http://0.0.0.0/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://224.0.0.1/",
    "http://100.64.0.1/",
    "http://198.18.0.1/",
    "http://[fc00::1]/",
    "http://[fe80::1]/",
    "http://192.0.2.1/",
    "http://[2001:db8::1]/",
])
def test_web_guard_blocks_non_public_addresses(url):
    import FRIDAY as F

    ok, _ = F._url_is_public(url)

    assert ok is False


@pytest.mark.parametrize("url", [
    "https://8.8.8.8/",
    "https://1.1.1.1/",
    "https://[2001:4860:4860::8888]/",
    "http://93.184.216.34/",
])
def test_web_guard_allows_public_addresses(url):
    import FRIDAY as F

    ok, _ = F._url_is_public(url)

    assert ok is True


def test_web_guard_allows_localhost_only_with_explicit_override(monkeypatch):
    import FRIDAY as F

    monkeypatch.setenv("FRIDAY_ALLOW_LOCAL_WEB", "1")

    ok, why = F._url_is_public("http://127.0.0.1:8765/")

    assert ok is True
    assert why == ""


def test_read_webpage_blocks_before_network(monkeypatch):
    import FRIDAY as F

    def explode(*_args, **_kwargs):
        raise AssertionError("blocked URL must not open a connection")

    monkeypatch.setattr(F, "build_opener", explode)

    out = F.read_webpage("http://127.0.0.1:8765/")

    assert out.startswith("Blocked:")


def test_redirect_to_localhost_is_blocked():
    import FRIDAY as F

    handler = F._SafeRedirectHandler()
    req = F.Request("https://example.com/")

    with pytest.raises(ValueError, match="blocked redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/")


def test_context_message_injects_the_auto_search(friday, monkeypatch):
    monkeypatch.setattr(friday, "AUTO_WEB", True)
    monkeypatch.setattr(friday, "web_search", lambda q: "1. Result\nhttps://source.example")
    monkeypatch.setattr(friday, "memory_context", lambda q: "")
    monkeypatch.setattr(friday, "body_status", lambda: "CPU 1%")
    monkeypatch.setattr(friday, "_ram_warning", lambda: "")

    text = friday.context_message([{"role": "user", "content": "latest Python release"}])["content"]

    assert "[WEB NOW" in text
    assert "https://source.example" in text
    assert text.rstrip().endswith("[BODY NOW] CPU 1%")


class _Resp:
    headers = {"Content-Type": "text/html; charset=utf-8"}

    def __init__(self, body):
        self._body = body

    def read(self, _n=-1):
        return self._body

    def geturl(self):
        return "https://example.com/page"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_read_webpage_prefers_main_and_skips_navigation(friday, monkeypatch):
    page = ("<html><body><nav>menu here</nav><main><h1>Title</h1>"
            "<p>Useful body text.</p></main><footer>footer junk</footer></body></html>")
    monkeypatch.setattr(friday, "_url_is_public", lambda url: (True, ""))
    monkeypatch.setattr(friday, "_open_url", lambda req, timeout=20: _Resp(page.encode()))

    out = friday.read_webpage("https://example.com/page")

    assert "Useful body text" in out
    assert "menu here" not in out and "footer junk" not in out


def test_decode_page_honours_meta_charset():
    import FRIDAY as F

    body = '<meta charset="cp1252"><p>café</p>'.encode("cp1252")

    assert "café" in F._decode_page(body)
