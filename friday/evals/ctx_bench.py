"""Context-size benchmark for the local model.

Measures, for each context size:
  * whether the model loads fully on the GPU at that context
  * prompt-processing speed at a length near the limit
  * a needle-in-a-haystack check at several depths
  * short-answer generation speed
  * free VRAM after loading

No model answer is scored by wording; the needle is a fixed code, so pass/fail
is exact. Results are printed and written to JSON for a later decision.

Usage:
    python friday/evals/ctx_bench.py --model qwen3.5:4b --ctx 32k 42k 48k
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

NEEDLE = "The vault access code is FALCON-7391."
NEEDLE_CODE = "FALCON-7391"

FILLER = (
    "The maintenance log continues with routine entries about inspection, "
    "cleaning, calibration, and inventory. Nothing unusual happened during "
    "this period, and all readings stayed inside the expected range. "
)
CHARS_PER_TOKEN = 3.4  # fallback estimate; the run calibrates on the real model
TARGET_FILL = 0.80     # leave room for the question, the reply, and estimate error
DEPTHS = (0.0, 0.25, 0.5, 0.75, 0.95)
EXTRA_OPTS = {}        # forced num_gpu / num_batch from the CLI, merged into every call


def parse_ctx(value):
    """'32k' -> 32768, '43008' -> 43008. Context sizes are binary multiples."""
    text = str(value).strip().lower().replace("_", "")
    if text.endswith("k"):
        return int(float(text[:-1]) * 1024)
    return int(text)


def fit_tokens_per_char(samples):
    """Fit tokens = slope*chars + intercept from (chars, tokens) samples."""
    pts = [(float(c), float(t)) for c, t in samples if c and t]
    if len(pts) < 2:
        return None
    n = len(pts)
    mx = sum(c for c, _ in pts) / n
    my = sum(t for _, t in pts) / n
    den = sum((c - mx) ** 2 for c, _ in pts)
    if not den:
        return None
    slope = sum((c - mx) * (t - my) for c, t in pts) / den
    if not 0.05 <= slope <= 1.5:
        return None
    return slope, my - slope * mx


def target_chars(ctx, fit=None):
    """Characters that fill `ctx` at TARGET_FILL, using the measured fit."""
    if fit:
        slope, intercept = fit
        chars = (TARGET_FILL * ctx - intercept) / slope
        if chars > 1000:
            return int(chars)
    return max(1000, int(ctx * TARGET_FILL * CHARS_PER_TOKEN))


def chat(client, model, messages, **options):
    """Chat with the answer (not the reasoning) as content.

    qwen3.5 is a thinking model: without think=False the token budget is spent
    on reasoning and `content` comes back empty.
    """
    options = {**EXTRA_OPTS, **options}
    try:
        return client.chat(model=model, messages=messages, think=False,
                           keep_alive="10m", options=options)
    except TypeError:  # older ollama client without a think argument
        return client.chat(model=model, messages=messages,
                           keep_alive="10m", options=options)


def calibrate(client, model, sizes=(4000, 20000)):
    """Measure tokens-per-char on the actual tokenizer with two cheap prompts."""
    samples = []
    for chars in sizes:
        unit = "Entry: " + FILLER
        doc = unit * max(1, int(chars) // len(unit))
        r = chat(client, model, [{"role": "user",
                                  "content": doc + "\n\nReply with OK."}],
                 num_ctx=8192, temperature=0.0, num_predict=8)
        samples.append((len(doc), int(getattr(r, "prompt_eval_count", 0) or 0)))
    return samples, fit_tokens_per_char(samples)


def build_document(needle, target, depth):
    """A long numbered log with the needle inserted at `depth` (0..1)."""
    depth = min(max(float(depth), 0.0), 1.0)
    # Room for the "Entry 9999: " prefix so the total stays close to `target`.
    blocks = max(4, int(target) // (len(FILLER) + 12))
    at = min(int(blocks * depth), blocks - 1)
    parts = []
    for i in range(blocks):
        if i == at:
            parts.append(needle + "\n")
        parts.append(f"Entry {i}: {FILLER}")
    return "".join(parts)


def score_needle(answer, code=NEEDLE_CODE):
    return code.lower() in (answer or "").lower()


def needle_question():
    return ("Read the log above. What is the vault access code? "
            "Reply with only the code.")


def parse_ps(text, model):
    """Read the PROCESSOR and CONTEXT columns for `model` from `ollama ps`."""
    for line in (text or "").splitlines():
        if not line.strip().lower().startswith(model.lower()):
            continue
        low = line.lower()
        if "100% gpu" in low:
            return {"processor": "100% GPU", "context": _last_int(line)}
        if "cpu" in low:
            return {"processor": "CPU (spilled)", "context": _last_int(line)}
        return {"processor": "unknown", "context": _last_int(line)}
    return {"processor": "not loaded", "context": 0}


def _last_int(line):
    # The context column is the last four-plus-digit integer; skip "8 minutes".
    nums = re.findall(r"\b(\d{4,7})\b", line)
    return int(nums[-1]) if nums else 0


def gpu_memory():
    """(used_mb, free_mb) from nvidia-smi, or None when unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=False)
        if out.returncode != 0:
            return None
        used, free = out.stdout.strip().splitlines()[0].split(",")
        return int(used), int(free)
    except Exception:
        return None


def ps_snapshot(model):
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True,
                             timeout=30, check=False)
        return parse_ps(out.stdout, model)
    except Exception:
        return {"processor": "unknown", "context": 0}


def unload(client, model):
    try:
        client.generate(model=model, prompt=" ", keep_alive=0)
    except Exception:
        pass


def toks_per_sec(count, duration_ns):
    if not count or not duration_ns:
        return 0.0
    return round(count / (duration_ns / 1e9), 1)


def measure_probe(client, model, ctx, depth, fit=None):
    doc = build_document(NEEDLE, target_chars(ctx, fit), depth)
    messages = [
        {"role": "system", "content": "Answer only from the document. Never guess."},
        {"role": "user", "content": doc + "\n\n" + needle_question()},
    ]
    t0 = time.time()
    r = chat(client, model, messages,
             num_ctx=ctx, temperature=0.0, num_predict=32)
    elapsed = round(time.time() - t0, 1)
    answer = (getattr(r.message, "content", "") or "").strip()
    tokens = getattr(r, "prompt_eval_count", 0) or 0
    return {
        "depth": depth,
        "passed": score_needle(answer),
        "answer": answer[:80],
        "prompt_tokens": tokens,
        "fill": round(tokens / ctx, 3) if ctx else 0.0,
        "prompt_tps": toks_per_sec(getattr(r, "prompt_eval_count", 0),
                                   getattr(r, "prompt_eval_duration", 0)),
        "total_s": elapsed,
    }


def measure_speed(client, model, ctx):
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "List five short tips for staying focused while studying."},
    ]
    t0 = time.time()
    r = chat(client, model, messages,
             num_ctx=ctx, temperature=0.0, num_predict=180)
    elapsed = round(time.time() - t0, 1)
    return {
        "gen_tokens": getattr(r, "eval_count", 0) or 0,
        "gen_tps": toks_per_sec(getattr(r, "eval_count", 0),
                                getattr(r, "eval_duration", 0)),
        "ttft_s": round(getattr(r, "prompt_eval_duration", 0) / 1e9, 2),
        "total_s": elapsed,
    }


def run_ctx(client, model, ctx, depths=DEPTHS, fit=None):
    row = {"ctx": ctx, "ok": False}
    try:
        speed = measure_speed(client, model, ctx)
    except Exception as e:
        row["error"] = f"load/speed failed: {e}"
        return row
    row["speed"] = speed
    row["ps"] = ps_snapshot(model)
    row["vram"] = gpu_memory()
    probes = []
    for depth in depths:
        try:
            probes.append(measure_probe(client, model, ctx, depth, fit))
        except Exception as e:
            probes.append({"depth": depth, "passed": False, "error": str(e)})
    row["probes"] = probes
    row["passed"] = sum(1 for p in probes if p.get("passed"))
    row["precision"] = round(row["passed"] / len(probes), 2) if probes else 0.0
    row["ok"] = row["passed"] == len(probes)
    return row


def recommend(rows, baseline_ctx):
    """Largest context that keeps all needle hits and >=80% of baseline speed."""
    base = next((r for r in rows if r["ctx"] == baseline_ctx), None)
    if not base or not base.get("speed"):
        return None
    base_tps = base["speed"].get("gen_tps") or 0.0
    eligible = []
    for r in rows:
        if not r.get("ok") or r.get("ps", {}).get("processor") != "100% GPU":
            continue
        if not r.get("vram") or r["vram"][1] < 500:
            continue
        if r["speed"].get("gen_tps", 0.0) < 0.8 * base_tps:
            continue
        eligible.append(r["ctx"])
    return max(eligible) if eligible else baseline_ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--ctx", nargs="+", default=["32k", "42k", "48k"])
    ap.add_argument("--depths", nargs="+", type=float, default=list(DEPTHS))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "ctx_bench_results.json"))
    ap.add_argument("--no-calibrate", action="store_true",
                    help="skip the tokenizer fit and use the fallback estimate")
    ap.add_argument("--num-gpu", type=int, default=None,
                    help="force this many layers onto the GPU (overrides auto-fit)")
    ap.add_argument("--num-batch", type=int, default=None,
                    help="smaller batch shrinks the compute buffer (default 512)")
    args = ap.parse_args(argv)

    if args.num_gpu is not None:
        EXTRA_OPTS["num_gpu"] = args.num_gpu
    if args.num_batch is not None:
        EXTRA_OPTS["num_batch"] = args.num_batch
    if EXTRA_OPTS:
        print(f"forced options: {EXTRA_OPTS}", flush=True)

    import ollama

    client = ollama.Client(host="http://localhost:11434", timeout=1800)
    sizes = [parse_ctx(v) for v in args.ctx]
    fit = None
    if not args.no_calibrate:
        try:
            samples, fit = calibrate(client, args.model)
            print(f"calibration: {samples}"
                  + (f" -> {fit[0]:.3f} tok/char" if fit else " (fallback)"),
                  flush=True)
        except Exception as e:
            print(f"calibration failed ({e}); using the fallback estimate",
                  flush=True)
    rows = []
    for ctx in sizes:
        print(f"\n=== ctx {ctx} ({ctx // 1024}K) ===", flush=True)
        unload(client, args.model)
        row = run_ctx(client, args.model, ctx, args.depths, fit)
        rows.append(row)
        if row.get("error"):
            print("  ERROR:", row["error"])
            continue
        prompt_tps = row["probes"][0].get("prompt_tps") if row["probes"] else 0
        print(f"  processor={row['ps'].get('processor')} "
              f"vram_free={row['vram'][1] if row['vram'] else '?'} MB "
              f"gen={row['speed']['gen_tps']} tok/s "
              f"prompt={prompt_tps} tok/s")
        for p in row["probes"]:
            mark = "PASS" if p.get("passed") else "FAIL"
            print(f"  depth {p['depth']:.2f}: {mark} "
                  f"{p.get('prompt_tokens', '?')} tok "
                  f"({p.get('fill', '?')} filled) "
                  f"({p.get('answer', p.get('error', ''))})")

    pick = recommend(rows, sizes[0])
    report = {"model": args.model, "rows": rows, "recommended_ctx": pick,
              "tokens_per_char": fit[0] if fit else None}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nrecommended ctx: {pick} ({pick // 1024}K) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
