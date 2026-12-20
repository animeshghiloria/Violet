# VIOLET

A personal, Jarvis-style AI assistant that runs on my laptop, controls my laptop and phone, searches the internet quickly, and helps me build projects. Built entirely with free and open-source tools.

## Goals

- **Do almost anything on the laptop**: run commands, manage files, open apps, automate the browser.
- **Connected devices**: use the phone to control the laptop, and (on Android) the laptop to control the phone.
- **Fast web search**: answer any question with up-to-date information and cited sources.
- **Project-building partner**: work inside my repos, remember project context, and delegate coding tasks to a coding agent.
- **Voice interface**: wake word, speech in, speech out, with a natural female voice.
- **Zero cost**: free tiers and open-source software only.
- **Private by design**: sensitive material stays on a local model.

## Architecture

```
          ┌──────────── Brain (LLM + tool-use loop) ────────────┐
          │  model router · memory (SQLite + FAISS) · search    │
          └───────────────────────┬─────────────────────────────┘
                                  │
                       Hub (FastAPI + WebSocket)
                   auth · command routing · audit log
                       ┌──────────┴──────────┐
                Laptop agent             Phone client
          (Python daemon, always on)  (PWA; ADB/Termux for Android control)
```

- **Brain:** a hand-written tool-use loop. The model picks a tool, the tool runs, the result goes back to the model, repeat until done.
- **Hub:** runs on the laptop. Devices connect to it over Tailscale, so no public server or port forwarding is needed.
- **Laptop agent:** exposes tools such as shell, file operations, app launching, and browser automation.
- **Phone:** a PWA served by the hub for control and voice. Android device control goes through ADB over wireless debugging, with Termux:API later.

## Tech stack

| Layer | Choice |
|---|---|
| Hub and laptop agent | Python, FastAPI, WebSockets |
| LLM routing | LiteLLM with failover between providers |
| Hosted models (free tiers) | Gemini (main), Groq (fast path) |
| Local model | Ollama, one 7-8B instruct model |
| Search | `ddgs` + `trafilatura` (SearXNG later) |
| Memory | SQLite + FAISS |
| Laptop control | Shell, Playwright, `pyautogui` as a last resort |
| Phone control | ADB (Android), Termux:API later |
| UI | React (Vite) PWA |
| Connectivity | Tailscale (free personal plan) |
| Notifications | ntfy |
| Speech-to-text | faster-whisper (CPU) |
| Text-to-speech | **Kokoro, voice `af_bella`** (Piper as offline fallback) |
| Wake word and VAD | openWakeWord, Silero VAD |
| Coding delegate | Aider or Gemini CLI |
| Secrets | `.env` / OS keyring, never placed in model context |

## Design principles

1. **Hybrid models.** Hosted free tiers for general work; the local model for anything touching private files, messages, or credentials. Free tiers can use submitted data for training, so private data never goes to them.
2. **Quota-aware.** Free tiers have rate limits, so requests are routed, cached, and counted, with automatic failover between providers.
3. **Structured tools over screenshots.** Prefer shell, Playwright, and accessibility APIs to vision-based computer control, which burns quota quickly.
4. **Safe by default.** Permission tiers:
   - Read-only actions run automatically.
   - Shell commands, deletions, messages, and anything irreversible need confirmation.
   - Every action is written to an audit log.
   - Web content is treated as untrusted and can never trigger high-risk tools on its own.
5. **Swappable parts.** The LLM, TTS, and search layers each sit behind one small interface.

## Target environment

- Laptop: 16 GB RAM, RTX 3050 (6 GB VRAM), Windows, Python 3.12 in a virtual environment.
- The local LLM gets the GPU. Whisper and TTS run on CPU.
- Phone: Android assumed (needed for device control); an iPhone can still act as a remote.

## Voice design

Wake word → voice activity detection → faster-whisper → LLM (streamed) → Kokoro, speaking each sentence as soon as it is complete. Speech can be interrupted (barge-in). The assistant is prompted to answer in short spoken sentences and keep long output as on-screen text.

## Roadmap

1. **Milestone 1:** LiteLLM router with failover, tool-use loop, `ddgs` search tool, permission-gated shell tool.
2. **Milestone 2:** FastAPI hub, laptop agent, PWA, Tailscale.
3. **Milestone 3:** Android control through ADB, persistent memory, ntfy notifications.
4. **Milestone 4:** Voice loop (wake word, VAD, Whisper, Kokoro streaming, barge-in).
5. **Later:** Playwright browser automation, computer use, coding-agent delegation, Termux:API.

## Status

- [x] Architecture and free stack decided
- [x] Python 3.12 virtual environment set up
- [x] Kokoro installed; voice `af_bella` chosen
- [x] `voice.py` (streaming TTS with barge-in) written
- [x] Confirm TTS latency on this laptop (~0.25–0.27x RTF on CPU, ~610–964 ms per sentence)
- [x] Milestone 1 (LiteLLM router with failover, tool-use loop, `ddgs` + `trafilatura` search, permission-gated shell + audit log)

## Name

VIOLET.
