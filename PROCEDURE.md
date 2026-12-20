# VIOLET — Project Procedure & Engineering Log

> **Append-only log:** Never delete or rewrite past entries in this file. Always append new dated entries at the bottom documenting **what** was done, **when**, **why**, and **how it was verified**.

---

## 2026-09-21 — Environment & Voice Audition Setup

- **What was done:**
  - Created Python 3.12 virtual environment in `venv/` with Kokoro (`kokoro`), `sounddevice`, `torch`, `httpx`, and audio/ML dependencies.
  - Created `audition.py` (`23:16`) to play a test phrase (`"Hello Boss, I'm Violet. All systems are online. What are we building today?"`) across candidate Kokoro voice IDs.
- **Why:**
  - Needed to establish an isolated Windows Python 3.12 environment and audition Kokoro voices (`af_*`, `am_*`, `bf_*`, `bm_*`, `hf_*`, `hm_*`) to pick Violet's natural female voice (`af_bella`) before building the rest of the assistant.

---

## 2026-12-09 — Core Streaming TTS Module (`voice.py`) & Initial CLI Prototype

- **What was done:**
  - Created `voice.py` (`20:28`) implementing Kokoro TTS (`VOICE = "af_bella"`, `SPEED = 1.0`, `SAMPLE_RATE = 24000`) with a background playback worker (`_player`), `speak()`, `speak_stream()` for sentence-by-sentence LLM token streaming, `wait()`, and `stop()` for barge-in interruption using an epoch counter (`_epoch`) + `_state_lock`.
  - Updated `audition.py` (`20:28`) to import and use `voice.py` instead of duplicating `KPipeline` and `sounddevice` playback code.
  - Created initial `violet.py` (`20:28`) wiring `voice.speak` / `voice.speak_stream` / `voice.stop` into an `httpx`-based OpenAI-compatible streaming loop with `--demo` and `--no-tts` flags (deferring `import voice` when `--no-tts` is set so text-only startup is instant).
- **Why:**
  - Separating TTS into `voice.py` provides a clean module that any assistant loop can stream tokens into while supporting immediate barge-in (`stop()`) without race conditions on stale audio chunks.
  - Reusing `voice.py` in `audition.py` avoids duplicated Kokoro initialization logic.
  - Building an initial `violet.py` prototype verified end-to-end streaming speech and CLI interaction before adding multi-provider routing and tools.
- **Verification:**
  - `py_compile` passed on `voice.py`, `audition.py`, `violet.py`.
  - `violet.py --help` and `violet.py --demo --no-tts` passed.
  - Kokoro synthesis check on `voice.py` (`speak`, `speak_stream`, `wait`, `stop` with `sounddevice` mocked) printed `VOICE_OK 2`.

---

## 2026-12-14 (21:21) — Architecture & Roadmap Defined (`README.md`)

- **What was done:**
  - Added `README.md` (`21:21`) defining VIOLET's full architecture, free/open-source tech stack, hybrid privacy & quota principles, permission tiers, target hardware (16 GB RAM, RTX 3050 6 GB VRAM, Windows, Python 3.12; GPU for local LLM, CPU for Whisper/TTS), and Milestones 1–4.
- **Why:**
  - Locked down clear boundaries before coding further: swappable interfaces per layer (LLM, TTS, search), hybrid hosted/local routing so private data stays on local Ollama, strict permission gating + audit logging for safety, and a milestone-by-milestone build plan.

---

## 2026-12-14 (21:50–21:52) — TTS CPU Benchmarking & Non-Blocking Pipeline Upgrade

- **What was done:**
  - Benchmarked Kokoro on this laptop (`cuda_available=False` in `venv`; CPU inference). Unwarmed `KPipeline` measured ~2.0–4.2 s synthesis per sentence (`0.65x–0.86x` RTF).
  - Upgraded `voice.py` (`21:52`) with:
    1. **3-stage non-blocking pipeline** (`_text_q` → `_synth_worker` → `_audio_q` → `_player`) so `speak_stream()` never stalls LLM token streaming or terminal output while Kokoro synthesizes.
    2. **Swappable `TTSEngine` protocol & `KokoroTTS` class** explicitly pinned to `device="cpu"` with background warmup (`"Hi."`) on worker startup.
    3. **Speech normalization**: `_CodeFenceFilter` (skips fenced ```` ```code``` ```` blocks aloud), `clean_for_speech()` (strips markdown links/headings/bullets/styling while preserving snake_case like `af_bella`), and `_split_sentences()` (avoids false breaks on abbreviations like `Dr.` or numbered list items like `1.`).
    4. **Latency metrics** via `get_metrics()` (`first_chunk_ms`, `synth_ms`, `audio_s`, `rtf`).
  - Checked off *"Confirm TTS latency on this laptop"* in `README.md`.
- **Why:**
  - Previously, calling `_synth()` synchronously inside `speak_stream()` blocked the LLM token consumer for ~2+ seconds at every sentence boundary. Moving synthesis to `_synth_worker` overlaps LLM generation, TTS synthesis, and audio playback cleanly.
  - Pinning Kokoro to CPU preserves all 6 GB VRAM on the RTX 3050 for the local LLM, per `README.md`.
  - Filtering markdown and fenced code blocks keeps spoken responses natural when Violet acts as a coding assistant.
- **Verification:**
  - Unit tests (`test_voice_unit.py` with `FakeEngine` + mocked `sounddevice`) passed (`UNIT_TESTS_OK enqueue=0.0ms`), verifying non-blocking queuing, markdown/fence filtering, `set_engine()`, and barge-in `stop()` queue clearing.
  - Live `voice.py` CPU playback run passed and measured **0.25x–0.27x RTF** (~610 ms synth for 2.28 s audio; ~964 ms synth for 3.85 s audio; 10.69 s total including initial model load + warmup + playback).

---

## 2026-12-14 (21:55–22:05) — Milestone 1: LiteLLM Router, Tool-Use Loop, Search & Permission-Gated Shell

- **What was done:**
  - Installed `litellm`, `ddgs`, `trafilatura`, and `python-dotenv` into `venv/`.
  - Created `.env.example` and `.gitignore` (`21:59`) so provider keys stay in `.env` / OS environment and out of git and model context.
  - Created `store.py` (`21:59`, updated `22:00` to close SQLite connections cleanly via `contextlib.closing`) managing `data/violet.db` and append-only `data/audit.jsonl` for:
    - Audit logging (`log_audit`, `recent_audit`)
    - Daily provider request/error/token counters (`record_usage`, `get_quota_summary`) and rate-limit cooldowns (`set_cooldown`, `get_cooldown`)
    - Shared TTL cache (`cache_get`, `cache_set`)
  - Created `llm.py` (`21:59`, updated `22:01` with `LITELLM_LOCAL_MODEL_COST_MAP=True` for fast offline-safe startup) implementing `LLMClient` protocol and `LLMRouter` with streaming tool-call assembly, quota tracking, cooldown skipping, and automatic failover across:
    - `main`: Gemini → Groq → local Ollama
    - `fast`: Groq fast → Gemini → local Ollama
    - `private`: local Ollama only (blocks all hosted providers)
  - Created `search.py` (`21:59`, updated `22:04` to return `[]` on `DDGSException` no-results) implementing `SearchClient` protocol and `DDGSSearch` (`ddgs` web search + `trafilatura` clean text extraction) backed by 15-minute SQLite caching.
  - Created `tools.py` (`21:59`) implementing `ToolRegistry` with permission tiers, secret guards, untrusted-web marking, and audit logging:
    - `read_only` (auto-run): `web_search`, `fetch_webpage`, `list_dir`, `read_file`
    - `confirm` (explicit user confirmation): `run_shell`, `write_file`
    - Secret guard (`is_sensitive_path`) blocks reading/writing `.env`, `*.pem`, `*.key`, `*secret*`, `*token*`, `*credential*`.
    - Any turn that reads web content sets `tainted_by_web=True`, wrapping web output as untrusted data and adding a prompt-injection warning to subsequent `confirm` prompts.
  - Created `brain.py` (`22:00`) implementing `Brain.run_turn()` — the hand-written tool-use loop with max step limit and spoken-friendly system prompt.
  - Updated `violet.py` (`22:00`) to wire `Brain`, `LLMRouter`, `ToolRegistry`, and queue-backed live `voice.speak_stream` with barge-in (`voice.stop()`) and `/route`, `/status`, `/audit`, `/voice`, `/stop`, `/clear`, `/exit` commands.
  - Checked off *"Milestone 1"* in `README.md` (`22:04`).
- **Why:**
  - Directly fulfills Milestone 1 and `README.md` Design Principles #1–#5: free-tier quota resilience via LiteLLM failover, strict local privacy option (`private` route + blocked secret file reads), untrusted web data isolation, human confirmation + append-only audit log for side effects (`run_shell`, `write_file`), and swappable interfaces (`LLMClient`, `SearchClient`, `TTSEngine`).
- **Verification:**
  - `py_compile` across all 8 Python modules (`store.py`, `llm.py`, `search.py`, `tools.py`, `brain.py`, `violet.py`, `voice.py`, `audition.py`) passed.
  - Integration test `test_m1.py` passed after the final edit (`M1_TESTS_OK`), verifying Gemini→Groq failover + cooldown skipping, strict `private` route isolation, `.env` read blocking, multi-step `web_search` → `run_shell` (denied then allowed) tool loop with untrusted-web taint warnings, and SQLite/JSONL audit entries.
  - `violet.py --help` and `violet.py --no-tts` interactive commands (`/status`, `/route private`, `/audit`, `/exit`) passed.
  - Live `DDGSSearch().search("Python 3.12 release notes", max_results=2)` ran outside the sandbox and returned 2 results (`https://www.python.org/downloads/release/python-3120/`).

---

## 2026-12-14 (22:08) — Created Append-Only `PROCEDURE.md`

- **What was done:**
  - Created `PROCEDURE.md` capturing all steps, dates, rationale, and verification from project inception (`2026-09-21`) through Milestone 1 (`2026-12-14`), with an append-only policy.
- **Why:**
  - Maintain a permanent, chronological record of every architectural decision, implementation step, and why it was made so future work never loses context.

---

## 2026-12-20 (22:27) — Initialized Git & Published to GitHub

- **What was done:**
  - Initialized local Git repository on branch `main` in `d:\Violet`.
  - Committed project source files, `README.md`, `PROCEDURE.md`, `.env.example`, and `.gitignore` (excluding `.env`, `venv/`, `data/`, `__pycache__/`, and `*.pyc`).
  - Created public GitHub repository `animeshghiloria/Violet` and pushed `main` to `origin`.
- **Why:**
  - Version-control the project from Milestone 1 onward, keep backups off the laptop, and track all future milestones cleanly on GitHub.
