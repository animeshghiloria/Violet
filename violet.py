from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import threading

from brain import Brain, format_tool_banner
from llm import LLMRouter
import store
from tools import ToolRegistry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Violet personal AI assistant")
    parser.add_argument(
        "--route",
        choices=["main", "fast", "private"],
        default="main",
        help="Default LLM routing tier (main=Gemini->Groq->Ollama, fast=Groq->Gemini->Ollama, private=Ollama only)",
    )
    parser.add_argument("--voice", default="af_bella", help="Kokoro voice ID")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier")
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken audio output")
    parser.add_argument("--workspace", default=".", help="Workspace directory for file/shell tools")
    return parser.parse_args()


def _print_status(router: LLMRouter, active_route: str) -> None:
    print(f"\nActive route: {active_route}")
    for name, info in router.status_report().items():
        today = info["today"]
        state = "ready" if info["configured"] else f"unconfigured ({info['config_note']})"
        if info["cooldown_s"] > 0:
            state = f"cooldown {info['cooldown_s']}s ({info['cooldown_reason']})"
        print(
            f"  - {name:10s} [{info['model']}] | {state} | "
            f"reqs={today['requests']} errs={today['errors']}"
        )


def _print_audit(limit: int = 10) -> None:
    entries = store.recent_audit(limit=limit)
    if not entries:
        print("\nNo audit entries recorded yet.")
        return
    print(f"\nRecent audit entries (latest {len(entries)}):")
    for item in entries:
        taint = " [TAINTED]" if item["tainted"] else ""
        print(f"  {item['ts']} | {item['event_type']} | {item['tier']} | {item['status']}{taint} | {item['detail']}")


def main() -> int:
    args = parse_args()
    voice = None
    if not args.no_tts:
        import voice as voice_mod

        voice = voice_mod
        if args.voice != voice.VOICE or args.speed != voice.SPEED:
            voice.set_voice(args.voice, speed=args.speed)

    router = LLMRouter()
    tools = ToolRegistry(workspace=Path(args.workspace))
    brain = Brain(router, tools)
    active_route = args.route

    greeting = "Hello Animesh, I'm Violet. All systems are online."
    print(f"Violet: {greeting}")
    if voice is not None:
        voice.speak(greeting)

    print("Commands: /route <main|fast|private>, /status, /audit, /voice <id>, /stop, /clear, /exit")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            if voice is not None:
                voice.stop()
            print("\nShutting down.")
            return 0

        # Barge-in: any new user input cuts off ongoing speech immediately.
        if voice is not None:
            voice.stop()

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            print("Shutting down.")
            return 0
        if user_input == "/stop":
            continue
        if user_input == "/clear":
            brain.clear_history()
            print("Conversation history cleared.")
            continue
        if user_input == "/status":
            _print_status(router, active_route)
            continue
        if user_input == "/audit":
            _print_audit()
            continue
        if user_input.startswith("/route "):
            candidate = user_input.split(maxsplit=1)[1].strip()
            if candidate in {"main", "fast", "private"}:
                active_route = candidate
                print(f"Route set to {active_route}.")
            else:
                print("Valid routes: main, fast, private")
            continue
        if user_input.startswith("/voice "):
            new_voice = user_input.split(maxsplit=1)[1].strip()
            if not new_voice:
                continue
            if voice is not None:
                voice.set_voice(new_voice)
                print(f"Voice set to {new_voice}.")
            else:
                print("TTS is disabled (--no-tts).")
            continue

        token_q: queue.Queue[str | None] | None = None
        tts_thread: threading.Thread | None = None
        printed_header = False

        if voice is not None:
            token_q = queue.Queue()
            tts_thread = threading.Thread(
                target=voice.speak_stream,
                args=(iter(token_q.get, None),),
                daemon=True,
            )
            tts_thread.start()

        def on_token(tok: str) -> None:
            nonlocal printed_header
            if not printed_header:
                print("Violet: ", end="", flush=True)
                printed_header = True
            print(tok, end="", flush=True)
            if token_q is not None:
                token_q.put(tok)

        def on_tool(name: str, raw_args: str) -> None:
            nonlocal printed_header
            if printed_header:
                print()
                printed_header = False
            print(format_tool_banner(name, raw_args), flush=True)

        try:
            result = brain.run_turn(
                user_input,
                route=active_route,
                on_token=on_token,
                on_tool=on_tool,
            )
            if printed_header:
                print(f"\n[{result.provider}:{result.model}]")
            elif result.reply:
                print(f"Violet: {result.reply}\n[{result.provider}:{result.model}]")
                if token_q is not None:
                    token_q.put(result.reply)
        except KeyboardInterrupt:
            if voice is not None:
                voice.stop()
            print("\n[interrupted]")
            continue
        except Exception as exc:
            if voice is not None:
                voice.stop()
            print(f"\n[Error: {exc}]")
            print("Tip: add GEMINI_API_KEY / GROQ_API_KEY in .env or start Ollama locally.")
            continue
        finally:
            if token_q is not None:
                token_q.put(None)
            if tts_thread is not None:
                tts_thread.join(timeout=2.0)


if __name__ == "__main__":
    sys.exit(main())
