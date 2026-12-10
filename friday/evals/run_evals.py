"""Hermetic evaluation harness for FRIDAY.

The harness never loads a model itself. It drives whatever client you hand it
through the same system prompt, tool schema, and tool-call parsing FRIDAY uses
at runtime, then scores the model's first decision against a case. Tests pass a
FakeClient; a real run passes ollama.Client.

Run for real (loads the model, so do it on AC), from the `friday/` directory:
    python -m evals.run_evals --model qwen3.5:4b

Cases live in `evals/cases.jsonl`, one JSON object per line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CASES_FILE = Path(__file__).with_name("cases.jsonl")
DOCS_CASES_FILE = Path(__file__).with_name("docs_cases.jsonl")


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, name, arguments):
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content="", tool_calls=None, thinking=None):
        self.content = content
        self.tool_calls = list(tool_calls or [])
        self.thinking = thinking


class _Chunk:
    def __init__(self, content="", tool_calls=None,
                 prompt_eval_count=None, eval_count=None):
        self.message = _Msg(content, tool_calls)
        self.prompt_eval_count = prompt_eval_count
        self.eval_count = eval_count


class FakeClient:
    """Replays scripted replies so the harness can be tested without a model.

    script: list of dicts, one per chat() call:
        {"text": "...", "tool_calls": [("name", {args})]}
    """

    def __init__(self, script):
        self._script = [dict(step) for step in script]
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if not self._script:
            return iter([_Chunk()])
        step = self._script.pop(0)
        calls = [_ToolCall(n, a) for n, a in step.get("tool_calls", [])]
        return iter([_Chunk(step.get("text", ""), calls)])


def load_cases(path=CASES_FILE):
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append(json.loads(line))
    return cases


def _first_decision(client, case):
    """Return (text, calls) for the model's first turn on a case."""
    import FRIDAY as F

    messages = [{"role": "system", "content": F.system_prompt()},
                {"role": "user", "content": case["prompt"]}]
    stream = client.chat(model=case.get("model", "eval"), messages=messages,
                         tools=F.TOOLS, stream=True,
                         options={"num_ctx": 4096, "temperature": 0.0})
    text, native = "", []
    for chunk in stream:
        text += getattr(chunk.message, "content", "") or ""
        native.extend(getattr(chunk.message, "tool_calls", []) or [])
    calls = [(tc.function.name, F.norm_args(tc.function.arguments)) for tc in native]
    if not calls:
        calls, text = F.extract_tool_calls(text)
    return text, calls


def score_case(case, text, calls):
    """Return (passed, detail). Pure, so it is easy to unit test."""
    want_tool = case.get("expect_tool")
    if want_tool:
        matching = [(n, a) for n, a in calls if n == want_tool]
        if not matching:
            got = [n for n, _ in calls] or "no tool call"
            return False, f"expected tool {want_tool!r}, got {got}"
        _name, args = matching[0]
        for key, needle in (case.get("expect_arg_contains") or {}).items():
            if key not in args:
                return False, f"missing arg {key!r} in {args}"
            if str(needle).lower() not in str(args[key]).lower():
                return False, f"arg {key!r}={args[key]!r} lacks {needle!r}"
        return True, f"called {want_tool} with {args}"
    needle = case.get("expect_text_contains", "")
    if calls:
        return False, f"expected no tool call, got {[n for n, _ in calls]}"
    needles = needle if isinstance(needle, list) else [needle]
    needles = [n for n in needles if n]
    if needles and not any(n.lower() in text.lower() for n in needles):
        return False, f"answer lacks any of {needles}: {text[:120]!r}"
    return True, "answered without a tool"


def run_case(client, case):
    text, calls = _first_decision(client, case)
    passed, detail = score_case(case, text, calls)
    return {"id": case["id"], "passed": passed, "detail": detail}


def score_retrieval(case, hits):
    """Score retrieval alone, independent of any model answer (no model needed)."""
    if case.get("expect_no_hits"):
        if hits:
            return False, f"expected no hits, got {len(hits)}"
        return True, "correctly found nothing"
    paths = case.get("expect_path_contains")
    paths = paths if isinstance(paths, list) else ([paths] if paths else [])
    texts = case.get("expect_text_contains")
    texts = texts if isinstance(texts, list) else ([texts] if texts else [])
    if not hits:
        return False, "no passages retrieved"
    if paths and not any(p.lower() in hits[0]["path"].lower() for p in paths):
        return False, f"top hit {hits[0]['path']!r} does not match {paths}"
    body = " ".join(h["text"].lower() for h in hits)
    if texts and not any(t.lower() in body for t in texts):
        return False, f"retrieved passages lack any of {texts}"
    return True, f"top hit {hits[0]['path']}"


def run_retrieval(conn, cases):
    import docs

    results = []
    for case in cases:
        hits = docs.search(conn, case["query"], k=case.get("k", 6))
        passed, detail = score_retrieval(case, hits)
        results.append({"id": case["id"], "passed": passed, "detail": detail})
    return results


def run_evals(client, cases):
    return [run_case(client, case) for case in cases]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run FRIDAY model evals.")
    parser.add_argument("--model", default=None, help="override the model tag")
    parser.add_argument("--cases", default=str(CASES_FILE))
    args = parser.parse_args(argv)

    import ollama

    client = ollama.Client(host="http://localhost:11434")
    cases = load_cases(args.cases)
    if args.model:
        for case in cases:
            case["model"] = args.model

    results = run_evals(client, cases)
    passed = sum(1 for r in results if r["passed"])
    for result in results:
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"[{mark}] {result['id']}: {result['detail']}")
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
