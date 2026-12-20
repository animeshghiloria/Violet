# voice.py
from collections.abc import Iterator
import queue
import re
import threading
import time
from typing import Protocol

import numpy as np
import sounddevice as sd
from kokoro import KPipeline

VOICE = "af_bella"
SPEED = 1.0
SAMPLE_RATE = 24000
REPO_ID = "hexgrad/Kokoro-82M"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "st.", "vs.", "etc.", "e.g.", "i.e.",
})
_LIST_NUMBER_RE = re.compile(r"(?:^|\s)\d+\.$")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_STYLE_RE = re.compile(r"(?<!\w)[*_`]{1,3}|[*_`]{1,3}(?!\w)")


class TTSEngine(Protocol):
    """Swappable text-to-speech synthesis interface."""

    sample_rate: int
    default_voice: str

    def warm(self, voice: str | None = None) -> None:
        """Preload model and voice weights."""
        ...

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (sample_rate, float32_audio) chunks for the given text."""
        ...


class KokoroTTS:
    """Kokoro-82M TTS backend running on CPU with per-language pipeline caching."""

    def __init__(
        self,
        default_voice: str = VOICE,
        repo_id: str = REPO_ID,
        device: str = "cpu",
    ) -> None:
        self.sample_rate = SAMPLE_RATE
        self.default_voice = default_voice
        self._repo_id = repo_id
        self._device = device
        self._pipelines: dict[str, KPipeline] = {}
        self._lock = threading.Lock()

    def _get_pipeline(self, voice: str) -> KPipeline:
        lang = voice[0] if voice else "a"
        with self._lock:
            if lang not in self._pipelines:
                self._pipelines[lang] = KPipeline(
                    lang_code=lang,
                    repo_id=self._repo_id,
                    device=self._device,
                )
            return self._pipelines[lang]

    def warm(self, voice: str | None = None) -> None:
        target_voice = voice or self.default_voice
        pipeline = self._get_pipeline(target_voice)
        for _ in pipeline("Hi.", voice=target_voice, speed=1.0):
            break

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        target_voice = voice or self.default_voice
        target_speed = SPEED if speed is None else speed
        pipeline = self._get_pipeline(target_voice)
        for _, _, audio in pipeline(text, voice=target_voice, speed=target_speed):
            yield self.sample_rate, audio.numpy()


_engine: TTSEngine = KokoroTTS(default_voice=VOICE)

_text_q: queue.Queue[tuple[int, str, str | None, float | None]] = queue.Queue()
_audio_q: queue.Queue[tuple[int, int, np.ndarray]] = queue.Queue()
_stop = threading.Event()
_state_lock = threading.Lock()
_epoch = 0
_last_metrics: dict[str, float] = {}


def clean_for_speech(text: str) -> str:
    """Strip markdown syntax so TTS reads natural prose instead of punctuation."""
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_STYLE_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_false_sentence_break(fragment: str) -> bool:
    stripped = fragment.strip()
    if not stripped:
        return True
    last_word = stripped.rsplit(maxsplit=1)[-1].lower()
    return last_word in _ABBREVIATIONS or bool(_LIST_NUMBER_RE.search(stripped))


def _split_sentences(buf: str) -> tuple[list[str], str]:
    parts = _SENTENCE_END.split(buf)
    if len(parts) <= 1:
        return [], buf
    sentences: list[str] = []
    carry = ""
    for part in parts[:-1]:
        combined = f"{carry} {part}".strip() if carry else part
        if _is_false_sentence_break(combined):
            carry = combined
        else:
            sentences.append(combined)
            carry = ""
    remainder = f"{carry} {parts[-1]}".strip() if carry else parts[-1]
    return sentences, remainder


class _CodeFenceFilter:
    """Strip fenced ```code``` blocks from a token stream so code is not read aloud."""

    def __init__(self) -> None:
        self._in_code = False
        self._pending = ""

    def feed(self, tok: str) -> str:
        self._pending += tok
        out: list[str] = []
        while True:
            idx = self._pending.find("```")
            if idx != -1:
                if not self._in_code and idx > 0:
                    out.append(self._pending[:idx])
                self._pending = self._pending[idx + 3:]
                self._in_code = not self._in_code
                continue

            # Keep up to 2 trailing chars in case a ``` delimiter spans tokens.
            hold = 2 if len(self._pending) >= 2 else len(self._pending)
            safe_len = len(self._pending) - hold
            if safe_len > 0:
                if not self._in_code:
                    out.append(self._pending[:safe_len])
                self._pending = self._pending[safe_len:]
            break
        return "".join(out)

    def flush(self) -> str:
        tail = "" if self._in_code else self._pending
        self._pending = ""
        self._in_code = False
        return tail


def _is_cancelled(epoch: int) -> bool:
    with _state_lock:
        return _stop.is_set() or epoch != _epoch


def _synth_worker() -> None:
    _engine.warm(VOICE)
    while True:
        epoch, text, voice, speed = _text_q.get()
        try:
            cleaned = clean_for_speech(text)
            if not cleaned or _is_cancelled(epoch):
                continue
            t_start = time.perf_counter()
            first_chunk_ms = None
            total_samples = 0
            sample_rate = SAMPLE_RATE
            for sr, audio in _engine.synthesize(cleaned, voice=voice, speed=speed):
                if _is_cancelled(epoch):
                    break
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t_start) * 1000.0
                sample_rate = sr
                total_samples += len(audio)
                _audio_q.put((epoch, sr, audio))
            if first_chunk_ms is not None and total_samples > 0:
                synth_ms = (time.perf_counter() - t_start) * 1000.0
                audio_s = total_samples / sample_rate
                _last_metrics.update({
                    "first_chunk_ms": first_chunk_ms,
                    "synth_ms": synth_ms,
                    "audio_s": audio_s,
                    "rtf": (synth_ms / 1000.0) / audio_s,
                })
        finally:
            _text_q.task_done()


def _player() -> None:
    while True:
        epoch, sr, audio = _audio_q.get()
        should_wait = False
        try:
            with _state_lock:
                if not _stop.is_set() and epoch == _epoch:
                    sd.play(audio, sr)
                    should_wait = True
            if should_wait:
                sd.wait()
        finally:
            _audio_q.task_done()


threading.Thread(target=_synth_worker, daemon=True).start()
threading.Thread(target=_player, daemon=True).start()


def _begin_speech() -> int:
    with _state_lock:
        _stop.clear()
        return _epoch


def _enqueue_text(text: str, epoch: int, voice: str | None = None, speed: float | None = None) -> None:
    if text.strip() and not _is_cancelled(epoch):
        _text_q.put((epoch, text, voice, speed))


def set_engine(engine: TTSEngine) -> None:
    """Swap the active TTS backend (e.g. Kokoro or Piper)."""
    global _engine, SAMPLE_RATE
    _engine = engine
    SAMPLE_RATE = engine.sample_rate
    _engine.warm(VOICE)


def set_voice(voice: str, speed: float | None = None) -> None:
    """Update the default voice (and optionally speed) and warm it."""
    global VOICE, SPEED
    VOICE = voice
    _engine.default_voice = voice
    if speed is not None:
        SPEED = speed
    _engine.warm(VOICE)


def get_metrics() -> dict[str, float]:
    """Return timing metrics for the most recently synthesized sentence."""
    return dict(_last_metrics)


def speak(text: str, voice: str | None = None, speed: float | None = None) -> None:
    """Queue a full piece of text for sentence-by-sentence speech."""
    epoch = _begin_speech()
    fence_filter = _CodeFenceFilter()
    prose = fence_filter.feed(text) + fence_filter.flush()
    sentences, remainder = _split_sentences(prose)
    for sentence in sentences:
        if _is_cancelled(epoch):
            return
        _enqueue_text(sentence, epoch, voice=voice, speed=speed)
    _enqueue_text(remainder, epoch, voice=voice, speed=speed)


def speak_stream(token_iter, voice: str | None = None, speed: float | None = None) -> None:
    """Feed streamed LLM tokens; queues each completed sentence without blocking."""
    epoch = _begin_speech()
    fence_filter = _CodeFenceFilter()
    buf = ""
    for tok in token_iter:
        if _is_cancelled(epoch):
            return
        prose = fence_filter.feed(tok)
        if not prose:
            continue
        buf += prose
        sentences, buf = _split_sentences(buf)
        for sentence in sentences:
            if _is_cancelled(epoch):
                return
            _enqueue_text(sentence, epoch, voice=voice, speed=speed)
    buf += fence_filter.flush()
    _enqueue_text(buf, epoch, voice=voice, speed=speed)


def wait() -> None:
    """Block until everything queued has finished synthesizing and playing."""
    _text_q.join()
    _audio_q.join()


def _drain_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
            q.task_done()
        except queue.Empty:
            break


def stop() -> None:
    """Barge-in: cut off speech immediately and clear pending text and audio."""
    global _epoch
    with _state_lock:
        _epoch += 1
        _stop.set()
        _drain_queue(_text_q)
        _drain_queue(_audio_q)
    sd.stop()


if __name__ == "__main__":
    t0 = time.perf_counter()
    speak("Hello Animesh, I'm Violet. All systems are online.")
    wait()
    print(f"Speak total={time.perf_counter() - t0:.2f}s metrics={get_metrics()}")
    fake_llm = iter("Streaming test. This sentence plays while the next one is generated. ".split(" "))
    speak_stream(tok + " " for tok in fake_llm)
    wait()
    print(f"Stream metrics={get_metrics()}")
