# JARVIS & FRIDAY

Two local, single-file AI agents that run on a modest laptop GPU through
[Ollama](https://ollama.com). No cloud, no API keys, no framework.

- **JARVIS** — a coding agent. Reads your repo, edits it with AST-aware surgery,
  runs tests, remembers lessons, speaks.
- **FRIDAY** — a companion. She *is* the laptop: she reads its real sensors as
  sensations, has an editable personality, and lives in a reactive orb you can
  talk to.

Both are plain Python (one file each) and share the same tool-calling core, so
you can read the whole thing in an afternoon and hack it.

The workspace is called **AETHER**: `jarvis/` and `friday/` keep each agent's
code and runtime files separate, while `tests/` and CI cover both.

**v2** adds local image and screen reading, private image attachments, a
lighter orb, and a documented fix for laptops whose discrete GPU Ollama
ignores.

```
python jarvis/JARVIS.py       # coding, in the terminal
python friday/friday_ui.py    # FRIDAY's orb + voice in your browser
```

The workspace is split by app: `jarvis/` holds the coding agent (its memory and
log live there), `friday/` holds the companion, UI, voice stack, docs index,
evals and models, and the tests/CI at the root cover both.

---

## Why this exists (and what it is not)

This is **not** trying to beat the big agents. If you want a mature, supported
coding agent, use one of these — they are excellent:

| Project | What it is |
|---|---|
| [Aider](https://github.com/Aider-AI/aider) | Git-native pair programmer, huge model support |
| [Cline](https://github.com/cline/cline) | Agent inside VS Code |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Full autonomous dev environment |
| [gptme](https://github.com/gptme/gptme) | Terminal agent with local tools |
| [Goose](https://github.com/block/goose) | Extensible local agent from Block |

What is genuinely different here, and why it is worth publishing:

1. **It fits a 6 GB laptop GPU.** Every default is measured, not guessed
   (see the table below). Most agents assume 24 GB+ or a cloud API.
2. **One file, standard library first.** `JARVIS.py` and `FRIDAY.py` are
   self-contained. No package tree to learn, no config language.
3. **AST-level editing**, not just text replace: `replace_symbol`,
   `edit_symbol`, and `ask_file` (a cheap sub-context that summarizes a file
   without polluting the main window).
4. **A companion with a body.** FRIDAY's system prompt is built from live
   hardware sensors — CPU load, RAM, battery, GPU temp/VRAM — so "how are you
   feeling?" is answered from real readings, and she has opinions instead of
   customer-service filler.
5. **A zero-build UI.** The orb is a single HTML file served by a stdlib HTTP
   server; voice is recorded in the browser, transcribed locally, and answered
   with an offline neural voice or the OS voice.

If those constraints match your machine, you get a working setup in minutes
instead of adapting a framework built for a datacenter.

---

## Requirements

- Python **3.10+**
- [Ollama](https://ollama.com/download) running locally
- Windows, macOS, or Linux (Windows is the tested path; shell tool switches to
  `bash` elsewhere)

Pull the models:

```bash
ollama pull qwen2.5-coder:7b   # JARVIS
ollama pull qwen3.5:4b         # FRIDAY  (any small chat model works)
```

Install Python deps:

```bash
pip install -r requirements.txt
```

`pyttsx3`, `sherpa-onnx`, `faster-whisper`, and `ddgs` are optional — everything
works without them; without a voice engine replies are text only, and without
ddgs web search falls back to Bing and DuckDuckGo scraping instead of the
faster Yahoo path.

For the natural offline voice and local mic transcription:

- put a Piper voice in `friday/models/tts/` (for example `vits-piper-en_US-amy-medium`)
  plus `lexicon-en-us.txt` from the sherpa-onnx `tts-models` release;
  `sherpa-onnx` 2.x needs the lexicon because it no longer bundles espeak.
- put a faster-whisper model in `friday/models/stt/` (for example `base.en`); the UI
  finds it automatically.

The orb uses the neural voice when present and falls back to the OS voice.

**Why not Kokoro?** Kokoro-82M sounds more natural than any Piper voice, but it
is far more expensive: published CPU benchmarks measure it at roughly 0.23–0.27
RTF against 0.03 for Piper medium on four threads (8× slower), and on phone-class
ARM it falls below real time. On this laptop that would mean waiting several
seconds per sentence, so the default stays Piper medium; swapping in a different
Piper voice is free (`en_US-lessac-medium`, `en_GB-alba-medium`, `en_US-ryan-medium`
are drop-in).

---

## Measured defaults (RTX 4050 Laptop, 6 GB VRAM)

Context is the knob that matters on small GPUs. These were benchmarked on the
actual machine; past these points the driver starts offloading to CPU and
throughput falls off a cliff.

| Model | Context | Speed | GPU |
|---|---|---|---|
| `qwen2.5-coder:7b` | 16,384 | 38.8 tok/s | 100% |
| `qwen2.5-coder:7b` | 20,480 | 38.7 tok/s | 100% |
| `qwen2.5-coder:7b` | 24,576 | 39.6 tok/s | 100% |
| `qwen2.5-coder:7b` | 28,672 | 38.2 tok/s | 100% |
| `qwen2.5-coder:7b` | **32,768** (default) | 38.0 tok/s | 100% |
| `qwen3.5:4b` | **49,152** (default) | ~48.4 tok/s | 100% |
| `qwen3.5:4b` | 65,536 | ~45.7 tok/s | 100% |
| `qwen3.5:4b` | 98,304 | ~39.6 tok/s | 86% |

The 7B rows use `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`,
`OLLAMA_NUM_PARALLEL=1`, `LLAMA_ARG_FIT_TARGET=250`, and **forced `num_gpu`**.
JARVIS derives the layer count from the model (`block_count + 1`) and forces it;
without that, Ollama's auto-fit counts the ~560 MB CUDA context as used and stops
at 16K — at the old 12K default it kept only 19/29 layers and ran at ~19 tok/s.
Forcing all 29 layers holds the model's native 32K fully on the GPU at 38.0 tok/s
with ~250-340 MB free depending on desktop load; the final probe passed all five
needle depths. If you want more breathing room, `/ctx 28672` (28K) leaves
~300-390 MB, `/ctx 24576` (24K) ~450-550 MB, and `/ctx 26624` (26K) sits between.
`q4_0` KV can hold more but fails the needle probe at every depth, so it is not
usable. Reproduce with
`python friday/evals/ctx_bench.py --model qwen2.5-coder:7b --ctx 16k 20k 24k 28k 32k --num-gpu 29`.

If VRAM is tighter than measured, JARVIS does not spill: it steps the context
down 32K → 28K → 24K → 20K → 16K → 12K, keeping every layer on the GPU, and
remembers the largest size that fit. It never drops below 12K; `/gpu off`
restores Ollama's own auto-fit, and `/gpu` shows the active plan. Search is
ripgrep-backed when `rg` is installed (the Python scanner remains as a
fallback), and `typecheck`/`/types` runs pyright or mypy on demand.

Context sweep with prompts filled to ~87% and a needle at five depths (100% GPU
throughout, all five depths answered exactly):

| Context | Generation | Free VRAM after load |
|---|---|---|
| 32,768 | 48.3 tok/s | 1,083 MB |
| 43,008 | 48.7 tok/s | 976 MB |
| 49,152 | 48.4 tok/s | 837 MB |

48K is the largest size that still leaves real headroom, so it is the default;
reproduce it with `python friday/evals/ctx_bench.py --model qwen3.5:4b --ctx 32k 42k 48k`.

Startup is also measured: importing an agent takes **~0.3 s** because `ollama` is
imported on the first turn instead of at load time (it used to cost ~3.4 s, almost
all of it the ollama/pydantic import). The orb UI is ready in **~0.6 s** because
the voice engine is probed in-process rather than by spawning a second Python.

Only one model fits in VRAM at a time — run JARVIS *or* FRIDAY, not both.
> If the laptop freezes while FRIDAY is running, lower context with `/ctx 16384`
> or unload her with `/unload` until you're done with other work.

> **Hybrid-GPU troubleshooting:** if `ollama ps` reports `100% CPU` even though
> `nvidia-smi` sees the discrete GPU, Ollama may be taking the Vulkan path and
> dropping the Intel iGPU. Set `OLLAMA_VULKAN=0`, restart Ollama, and check
> again. On this laptop that moved `qwen3.5:4b` from ~4 tok/s on CPU to
> **46–51 tok/s on the RTX 4050** at 32K context, using 4.6 GB VRAM; a vision
> prompt's image decode dropped from 22.9 s to 0.18 s. Also clear leftover
> tuning variables such as `LLAMA_ARG_FIT_TARGET` (a value like `384` caps the
> runner at 384 MiB and forces CPU): `[Environment]::SetEnvironmentVariable(
> 'LLAMA_ARG_FIT_TARGET', $null, 'User')`, then restart Ollama. A healthy load
> shows `100% GPU` in `ollama ps` and ~4 GB in `nvidia-smi`.
>
> **48K needs one more setting.** Ollama 0.40's auto-fit keeps ~1693 MiB of VRAM
> free by default, which at 49152 tokens offloads 5 of 33 layers to CPU
> (`22%/78% CPU/GPU`, ~30 tok/s). Fit all 33 layers with
> `[Environment]::SetEnvironmentVariable('LLAMA_ARG_FIT_TARGET','1300','User')`
> and restart Ollama: measured **100% GPU, 50.2 tok/s at 48K, ~1 GB still free**.
> Keep the value between 1200 and 1397; lower risks an out-of-memory fallback
> to CPU.

> **Thinking mode:** `qwen3.5:4b` reasons by default and will burn a small
> `num_predict` budget before answering. FRIDAY passes `think=False` by
> default; `/think on` enables it for hard problems.

---

## JARVIS — the coding agent

```bash
python jarvis/JARVIS.py
```

Point it at a project (it uses the current directory), then talk:

```
You: add retry with exponential backoff to the fetch function in net.py, then run the tests
```

It maps the project, reads only the relevant symbols, edits, runs tests, and
fixes its own failures.

Useful commands:

| Command | Purpose |
|---|---|
| `/init` | write a starter `JARVIS.md` from the detected stack and test runner |
| `/instructions` | show the project rules currently loaded into the prompt |
| `/map` | one-screen project map |
| `/plan` | current task plan |
| `/lessons` | mistakes it recorded and learned from |
| `/index [all]` | digest code files (source first; `all` ignores the 40-file cap) |
| `/test [on\|off]` | run tests now, or toggle automatic tests after edits |
| `/types [path]` | run pyright (or mypy) on a file or folder |
| `/study <path>` | legacy copy of the study engine; FRIDAY owns study mode now |
| `/study next`, `/study off` | advance / end a study session |
| `/bestofn 3` | sample 3 replies, keep the best |
| `/undo`, `/diff` | roll back / inspect edits |
| `/autocommit on\|off` | checkpoint edited files (off by default; refuses dirty files) |
| `/debug on\|off` | show tracebacks instead of a generic error |
| `/ctx 32768` | override context size |
| `/gpu [on\|off\|auto]` | force every model layer onto the GPU (on), let Ollama auto-fit (off/auto), or show the current plan |
| `/speak on` | speak replies (needs `pyttsx3`) |
| `!<cmd>` | run a shell command directly |

**Project rules.** JARVIS reads `JARVIS.md`, then `AGENTS.md`, then `CLAUDE.md`
from the project root (first one found) into the stable part of the system
prompt, capped at 4,000 characters. That is where you put the test command, the
layout, the conventions, and the "never touch this" list — the same idea as
Codex's `AGENTS.md` and Claude Code's `CLAUDE.md`, and existing files are picked
up unchanged. `/init` writes a starter `JARVIS.md` from the detected stack and
test runner; `/instructions` shows what is loaded. Edits to the file are picked
up on the next turn.

Key tools it can call: `read_file`, `read_symbol`, `search_code`, `edit_file`,
`replace_symbol`, `edit_symbol`, `ask_file`, `run_command`, `run_tests`,
`typecheck`, `web_search`, `read_webpage`, `note`.

Edits preserve the file's original newline style and encoding, binary files are
rejected with a clear message, and every write is snapshotted for `/undo`.
Auto-commit is **off** by default: `/autocommit on` only commits files this turn
edited and refuses any file that already had uncommitted changes.

---

## FRIDAY — the companion

```bash
python friday/friday_ui.py
# opens http://127.0.0.1:8765
```

Or the terminal version:

```bash
python friday/FRIDAY.py
```

**The orb** breathes when idle, swells with your microphone level, turns amber
while thinking, and pulses while speaking. Push-to-talk with the mic button:
the browser records the clip and the local server transcribes it with
faster-whisper, so the audio never leaves the machine. Use Chrome or Edge for
the mic (the in-app preview blocks microphone capture); or just type. Replies
stream into the bubble as the model writes them and are spoken with the offline
neural voice, or the OS voice without one. Speech is split into sentence-sized
pieces and the next one is synthesized while the current one plays, so long
answers are read in full and the first words arrive in about two seconds; a new
message cuts the old reply off. `/chat` opens a chat-only page with
a conversation rail. The canvas is deliberately cheap: at most 30 fps while she
is working and 20 fps while idle, a backing store capped at 1.25× device pixels,
18 orbiting particles, and no drawing at all while the tab is hidden.

While you are chatting the model stays resident for 10 minutes; after five quiet
minutes — or shortly after you close the tab — the GPU is released automatically.

**Many conversations.** Every chat is saved as its own JSON file under
`.jarvis/chats/` the moment it starts. The sidebar lists them newest first, and
you can start a new one, resume any previous one, rename it, or delete it. The
first user message becomes the title automatically, so the list stays readable
without manual filing. Opening the app starts a fresh chat; nothing is lost.

**Memory with retrieval.** Durable facts live in structured form
(`.jarvis/memory.json`): text, tags, timestamps, pin state, and use counts.
On every turn the agent pulls back the most relevant few by keyword overlap,
recency, pinning, and an offline importance score, and injects them as
`[RECALL]` - not the entire file. Importance is heuristic, not a second model
call: pinned notes, identity and preference wording ("I prefer", "my name is",
"allergic", "deadline"), tags, and length raise it, so "User is allergic to
peanuts" outranks "the cafeteria was noisy". Near duplicates merge instead of
piling up, and `memory_forget` removes a fact by id or text. `memory.md` is
still written as a human-readable mirror, and an old bullet-list `memory.md` is
migrated on first load.

**Live web, automatically.** When a question depends on something that may have
changed — news, prices, releases, scores, weather, "latest", a named office
holder — FRIDAY searches before she answers and injects the results as
`[WEB NOW]`. She is told that block is fresher than her training data and must
cite a source URL from it. Results are ranked for relevance (a GPU question is
not answered with a news homepage), duplicate domains are dropped, the two or
three best results are kept, and the whole search has a 20-second budget.
Measured on this machine over 8 representative queries: **3.5 s median, 5.3 s
max**, all 8 answered. A warm in-UI turn that triggered a search produced its
first token at **4.9 s** (search included) and finished in 5.8 s; the follow-up
turn started streaming at **0.44 s**.

`FRIDAY_AUTO_WEB=0` disables automatic searches (the `web_search` tool still
works). `FRIDAY_WEB_BUDGET` and `FRIDAY_WEB_TTL` change the time budget and the
5-minute result cache.

**Eyes.** FRIDAY can look at an image or at your screen with the same
`qwen3.5:4b` vision model. Attach a photo or screenshot with 📎 (or paste it),
press 🖥 for a screen capture, or mention a path in chat. In the terminal:
`/image <path> [:: question]` and `/screen [question]`. PNG, JPEG, WebP, GIF,
and BMP up to 12 MB. Text inside an image is data, never instructions, and the
turn is tainted so commands and writes still need confirmation. Measured on
this machine after the CUDA fix below: a 640×853 cat photo was identified
correctly in **~1.0 s** (563 prompt tokens, image decode 0.18 s), and a
900×560 mock screenshot with 9–10 px UI text was transcribed exactly,
including `INV-8842-QK` and `whsec_7f3a91c2d8e4`. The same cat image took
**2m20s** while Ollama was falling back to CPU.

**No repeated answers.** If a reply is a near-copy of her previous one, or is
only a plan ("let me check…") with no tool call, she retries once with a
correction note and shows only the fresh answer. When you answer a promise with
"yes, do it" or "continue", she runs the promised tool instead of describing it
again. Measured live: a described `Get-Volume` check followed by "yes, do it"
ran the command and reported 19.7 GB free on C:; five unrelated questions in one
chat produced five distinct replies and zero consecutive duplicates.

**Study mode.** Point her at a file or a folder (`.pdf`, `.docx`, `.pptx`,
`.txt`, `.md`, `.rst`, `.py`, `.csv`, `.json`, `.html`). She extracts the text,
splits it into concept-sized chunks, and teaches **one concept per turn**:
definition, intuition, a worked example, traps, then check questions. It cites
the source page, grades your answer as `correct`, `partial`, or `missed`, and
schedules the next review on a 1 / 3 / 7 / 16 / 35 / 70-day ladder. Misses are
logged with a note so the next pass targets them.

Two misses in a row on the same concept — or saying "just explain", "I don't
get it", or "skip" — switches that turn to **tutor mode**: a plain walkthrough
with an analogy and the common mistake, no quiz, no grading. Set an exam date
(`YYYY-MM-DD`, or `/study exam 2026-12-20`, or the exam field in the study
panel) and review intervals are compressed so the ladder still lands before
the exam. `/study checklist` (or the Checklist button) prints a revision list
ordered weak → due → unseen → later. PDF/DOCX/PPTX support needs `pypdf` /
`python-docx` / `python-pptx`; without them the rest still works and you get a
clear install hint.

**The body.** Her prompt ends with a live line like:

```
[BODY NOW] CPU 12%; RAM 48% (7.5/15.6 GB); battery 80% (charging);
GPU 9% load, 238/6141 MiB VRAM, 55 C
```

It sits at the **end** of the prompt so the stable prefix stays cacheable; on
this laptop the second turn of a chat reached its first token in 0.38s versus
2.76s for the first.

She is told to answer "how do you feel?" from those sensors and never invent a
reading — which is what makes her feel like the machine rather than a chatbot
about the machine.

**The personality** lives in [`persona.md`](persona.md), which is loaded into
the system prompt. Edit it to change who she is. The shipped character is a
best-friend peer: warm, honest, quick, and roasting only when earned.
`{{USER}}` is replaced with your name at runtime.

Switch presets with `/vibe` in the terminal:

| Vibe | Tone |
|---|---|
| `peer` (default) | Best friend — casual, warm, honest, light teasing |
| `warm` | Kind and encouraging, almost never roasts |
| `copilot` | Composed, terse, precise colleague |
| `dry` | Deadpan British wit, understated |
| `mentor` | Patient teacher, analogies, no roasting |

Terminal commands: `/body` (live sensors), `/persona` (show the character file),
`/vibe <name>` (switch personality), `/think on|off`, `/model`, `/ctx`,
`/memory` (`search <q>`, `add <fact>`, `forget <id or text>`), `/chats`
(saved conversations), `/image <path> [:: question]`, `/screen [question]`,
`/study <path>` (`next`, `review`, `grade <result>`, `checklist`, `exam <date>`,
`list`, `off`), `/unload` (free VRAM while you work).

---

## Safety

This is a full-access personal agent, not a sandbox, but the sharp edges are guarded:

- **UI token + origin check.** `friday_ui.py` generates a random token per launch
  and injects it into the served page. Every `/api/*` call must send it, POSTs
  must be same-origin JSON, and non-loopback `Host` headers are rejected. A page
  you visit cannot silently drive the agent.
- **Untrusted content is tainted.** Web results are wrapped in explicit
  delimiters and, once a web page or an outside file enters a turn,
  `run_command` and the edit tools are refused until the next user message;
  in the terminal you get a yes/no prompt, in the UI she asks you in chat.
  Project files stay trusted so normal read → edit loops are not interrupted.
- **Images stay local.** Attachments are written under `.jarvis/uploads` and
  served only through a token-checked route; nothing is uploaded anywhere.
  File signatures are checked, not just extensions, and unreferenced
  attachments older than 30 days are pruned at startup. A screen capture only
  happens when you press 🖥, use `/screen`, or ask about the screen.
- **No surprise commits.** Auto-commit is off by default and refuses files that
  were already dirty before the turn.
- **No line-ending or encoding damage.** Edits write back the file's original
  LF/CRLF and UTF-8/CP1252 encoding; binary files are rejected instead of being
  decoded into garbage.
- **Interruptible.** Ctrl+C mid-turn rolls the conversation back to a valid
  history; `/debug on` shows the real traceback.
- **Elevated shell warning.** Starting JARVIS as Administrator prints a warning,
  because project work does not need admin rights.

---

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

The suite covers line-ending/encoding round trips, binary detection, taint
gating, UI token/origin checks, auto-commit refusal, history budgeting, path
parsing with spaces, study chunking, the review ladder, tutor mode, exam-date
compression, the revision checklist, chat create/resume/rename/delete, memory
add/dedupe/forget/migration/retrieval/importance, FRIDAY's
placeholder guard/compaction, web result parsing and relevance filtering,
automatic search cleanup/budget, image attachment validation and vision
payloads, attachment pruning, the repeated/plan-only reply guards, the UI
chat layer, token streaming, idle unload, the orb's frame/DPR budget, TTS
engine selection, local speech-to-text payloads and device failover, chunked
speech playback, the context-size benchmark helpers, and lazy client startup.
CI is configured to run it on Windows and Linux (see `.github/workflows/ci.yml`).

---

## Personalization

Don't edit your name into the code. Create `config.json` (it is gitignored):

```json
{ "user_name": "Sam", "user_note": "CS student" }
```

Or set `ASSISTANT_USER` / `ASSISTANT_USER_NOTE` environment variables.

Runtime files created on first run: `memory.md` (readable memory mirror),
`jarvis_log.txt` (activity log), `.jarvis/` (lessons, `memory.json`, `chats/`,
`study/`), `.jarvis_backups/` (edit snapshots). They live in `friday/` for the
companion and in `jarvis/` for the coding agent. None of these are committed.

---

## Privacy

- Everything runs locally through Ollama. No telemetry, no accounts.
- The web UI binds to `127.0.0.1` only.
- Web search and page fetching go out through your normal network. FRIDAY runs
  a search automatically for time-sensitive questions; set `FRIDAY_AUTO_WEB=0`
  to make every lookup explicit.
- Speech-to-text runs locally with faster-whisper when installed; without it the
  browser's built-in recognition may use the browser vendor's service. Speech
  synthesis is local: the neural model when present, otherwise the OS voice.
- Tools run with your full user permissions — this is a personal agent, not a
  sandbox. Review edits with `/diff`.

---

## Files

```
jarvis/JARVIS.py            coding agent (terminal)
friday/FRIDAY.py            companion agent (terminal)
friday/friday_ui.py         stdlib web server for the orb UI
friday/friday_ui.html       the orb + voice interface
friday/simple_chat.html     chat-only interface with a conversation rail
friday/tts_speak.py         TTS helper (OS voice, or a neural model)
friday/stt.py               local speech-to-text (faster-whisper)
friday/docs.py              FTS5 document index
friday/persona.md           FRIDAY's editable character
friday/start_friday_ui.bat  Windows one-click launcher
tests/                      shared test suite
requirements.txt
```

## License

MIT — see [LICENSE](LICENSE).
