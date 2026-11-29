"""Speech pipeline: energy VAD segmentation over EVERY audio sample, then faster-whisper (multilingual, en/hi).

The segmenter is cheap and never blocks on the model: finished speech segments go into an unbounded queue, so a
slow transcription creates a visible backlog (reported in metrics) instead of lost speech.
"""
from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .ringbuffer import AudioRingBuffer, Cursor

log = logging.getLogger("visionassist.asr")

# Whisper is known to "hear" these in noise / silence.
_HALLUCINATIONS = re.compile(
    r"^(thank you\.?|thanks for watching!?|thank you for watching\.?|subtitles by.*|you\.?|bye\.?|"
    r"please subscribe.*|\.+|♪+|music|धन्यवाद\.?|शुक्रिया\.?)$", re.I)


@dataclass
class Segment:
    start: int                  # absolute sample index
    end: int
    audio: np.ndarray
    kind: str = "caption"       # caption | question | partial
    created: float = field(default_factory=time.monotonic)
    language: str | None = None
    callback: Callable | None = None


class EnergyVAD:
    """Frame-level speech/non-speech with an adaptive noise floor and hangover.

    Works on 30 ms frames. A frame is voiced when its energy is ``threshold_db`` above the running noise floor.
    A segment opens after ``min_voiced`` voiced frames, closes after ``hangover`` s of silence or at ``max_len`` s.
    """

    def __init__(self, sr: int = 16000, threshold_db: float = 10.0, hangover: float = 0.6, min_speech: float = 0.25,
                 max_len: float = 8.0, pre_roll: float = 0.3):
        self.sr = sr
        self.frame = int(sr * 0.03)
        self.threshold_db = threshold_db
        self.hang_frames = int(hangover / 0.03)
        self.min_frames = max(1, int(min_speech / 0.03))
        self.max_samples = int(max_len * sr)
        self.pre_roll = int(pre_roll * sr)
        self.noise_db = -60.0
        self.in_speech = False
        self.voiced_run = 0
        self.silence_run = 0
        self.seg_start = 0

    def frame_db(self, x: np.ndarray) -> float:
        return float(10 * np.log10(np.mean(x * x) + 1e-10))

    def process(self, frame: np.ndarray, frame_start: int) -> list[tuple[int, int]]:
        """Feed one frame (absolute start index). Returns closed (start, end) segments."""
        db = self.frame_db(frame)
        voiced = db > self.noise_db + self.threshold_db and db > -55
        if not voiced:                       # track the floor only on non-voiced frames (slow up, fast down)
            a = 0.05 if db > self.noise_db else 0.3
            self.noise_db = (1 - a) * self.noise_db + a * db
        closed: list[tuple[int, int]] = []
        end = frame_start + len(frame)
        if not self.in_speech:
            self.voiced_run = self.voiced_run + 1 if voiced else 0
            if self.voiced_run >= self.min_frames:
                self.in_speech = True
                self.silence_run = 0
                self.seg_start = max(0, frame_start - (self.voiced_run - 1) * self.frame - self.pre_roll)
        else:
            self.silence_run = 0 if voiced else self.silence_run + 1
            if self.silence_run >= self.hang_frames or end - self.seg_start >= self.max_samples:
                closed.append((self.seg_start, end))
                self.in_speech = False
                self.voiced_run = 0
                if self.silence_run < self.hang_frames:      # cut by max length while still talking: continue
                    self.in_speech, self.seg_start, self.silence_run = True, end, 0
        return closed


class WhisperASR:
    """faster-whisper wrapper. Loaded once, reused; transcription restricted to English/Hindi."""

    def __init__(self, model: str, models_dir, device: str = "cpu", compute_type: str = "int8", threads: int = 2,
                 beam: int = 1, hindi_model: str = ""):
        from faster_whisper import WhisperModel

        def load(name):
            local = models_dir / "whisper" / f"faster-whisper-{name}"
            src = str(local) if (local / "model.bin").exists() else name
            return WhisperModel(src, device=device, compute_type=compute_type, cpu_threads=threads,
                                download_root=str(models_dir / "whisper"))
        self.name = model
        self.model = load(model)
        # optional larger model used only for segments identified as Hindi (base is weak on Hindi; small is ~3x slower)
        self.hi_model = None
        if hindi_model and hindi_model != model:
            local = models_dir / "whisper" / f"faster-whisper-{hindi_model}"
            if (local / "model.bin").exists():
                self.hi_model = load(hindi_model)
                self.name = f"{model} (Hindi: {hindi_model})"
        self.beam = beam
        self.lock = threading.Lock()

    # Devanagari context steers Whisper to write Hindi in Devanagari (it otherwise often emits Urdu script)
    HI_PROMPT = "नमस्ते, यह हिंदी में बातचीत है।"

    def pick_language(self, audio: np.ndarray) -> tuple[str, float]:
        """Language ID restricted to English vs Hindi (Urdu probability counts as Hindi: same spoken language)."""
        # the larger (Hindi) model, when loaded, is much more reliable at telling Hindi from English
        _, _, probs = (self.hi_model or self.model).detect_language(audio)
        p = dict(probs or [])
        hi_p, en_p = p.get("hi", 0.0) + p.get("ur", 0.0), p.get("en", 0.0)
        return ("hi", hi_p / max(hi_p + en_p, 1e-9)) if hi_p > en_p else ("en", en_p / max(hi_p + en_p, 1e-9))

    def transcribe(self, audio: np.ndarray, language: str = "auto") -> dict:
        t0 = time.perf_counter()
        with self.lock:
            if language in ("en", "hi"):
                lang, prob = language, 1.0
            else:
                lang, prob = self.pick_language(audio)
            m = self.hi_model if (lang == "hi" and self.hi_model is not None) else self.model
            segs, info = m.transcribe(audio, language=lang, beam_size=self.beam, vad_filter=False,
                                               condition_on_previous_text=False, without_timestamps=True,
                                               temperature=0.0, initial_prompt=self.HI_PROMPT if lang == "hi" else None)
            segs = list(segs)
            detected = lang
        kept = [s for s in segs if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) and s.avg_logprob > -1.5]
        text = " ".join(s.text.strip() for s in kept).strip()
        if lang == "hi" and self.HI_PROMPT.strip("।") in text:      # prompt echoed on near-silence
            text = text.replace(self.HI_PROMPT, "").replace(self.HI_PROMPT.strip("।"), "").strip(" ।")
        if _HALLUCINATIONS.match(text or "."):
            text = ""
        return {"text": text, "language": detected, "language_probability": round(float(prob), 2),
                "latency_ms": (time.perf_counter() - t0) * 1000, "audio_s": len(audio) / 16000}


class SpeechPipeline:
    """Segmenter thread (lossless cursor over the ring) + transcriber thread (priority queue)."""

    def __init__(self, ring: AudioRingBuffer, asr_factory: Callable[[], WhisperASR], on_caption: Callable[[dict], None],
                 metrics=None, threshold_db: float = 10.0, language: str = "auto"):
        self.ring = ring
        self.asr_factory = asr_factory
        self.on_caption = on_caption
        self.metrics = metrics
        self.language = language
        self.vad = EnergyVAD(ring.sr, threshold_db=threshold_db)
        self.continuous = False             # captions on/off (Deaf mode); questions always work
        self._q: "queue.PriorityQueue" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.cursor: Cursor | None = None
        self.segments_found = 0
        self.transcribed = 0
        self.error: str | None = None
        self._busy = False

    # ---------------------------------------------------------------- control
    def start(self) -> None:
        self._stop.clear()
        self.cursor = Cursor(self.ring, "asr")
        self._threads = [threading.Thread(target=self._segment_loop, name="asr-segmenter", daemon=True),
                         threading.Thread(target=self._transcribe_loop, name="asr-transcriber", daemon=True)]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put((99, next(self._seq), None))

    def backlog_seconds(self) -> float:
        pending = sum(len(item[2].audio) for item in list(self._q.queue) if item[2] is not None)
        return round(pending / self.ring.sr, 2)

    def submit_question(self, start: int, end: int, callback: Callable[[dict], None]) -> None:
        """Push-to-talk: transcribe an exact span of the continuous stream, ahead of captions."""
        audio, lost = self.ring.read(start, end)
        seg = Segment(start, end, audio, kind="question", callback=callback)
        self._q.put((0, next(self._seq), seg))

    # ---------------------------------------------------------------- threads
    def _segment_loop(self) -> None:
        frame = self.vad.frame
        while not self._stop.is_set():
            x = self.cursor.take(frame, timeout=0.5)
            if x is None:
                continue
            start = self.cursor.pos - len(x)
            for s, e in self.vad.process(x, start):
                self.segments_found += 1
                if not self.continuous:
                    continue
                audio, lost = self.ring.read(s, e)
                if lost and self.metrics:
                    self.metrics.inc("asr_lost_samples", lost)
                if len(audio) < int(0.3 * self.ring.sr):
                    continue
                self._q.put((1, next(self._seq), Segment(s, e, audio)))
            if self.metrics:
                self.metrics.gauge("asr_backlog_s", self.backlog_seconds())
                self.metrics.gauge("asr_cursor_lag_s", round(self.cursor.backlog() / self.ring.sr, 2))
                if self.cursor.overrun_samples:
                    self.metrics.gauge("asr_overrun_samples", self.cursor.overrun_samples)

    def _transcribe_loop(self) -> None:
        asr = None
        while not self._stop.is_set():
            _, _, seg = self._q.get()
            if seg is None:
                break
            if asr is None:
                try:
                    asr = self.asr_factory()
                except Exception as exc:  # noqa: BLE001
                    self.error = f"ASR unavailable: {exc}"
                    log.exception("ASR load failed")
                    if seg.callback:
                        seg.callback({"text": "", "error": self.error})
                    continue
            self._busy = True
            try:
                res = asr.transcribe(seg.audio, self.language)
            except Exception as exc:  # noqa: BLE001  keep the pipeline alive
                log.exception("transcription failed")
                res = {"text": "", "error": str(exc), "latency_ms": 0, "language": None}
            finally:
                self._busy = False
            self.transcribed += 1
            arrival = self.ring.time_of(seg.end)
            res.update(kind=seg.kind, start_s=round(seg.start / self.ring.sr, 2), end_s=round(seg.end / self.ring.sr, 2),
                       end_to_end_ms=round((time.monotonic() - arrival) * 1000) if arrival else None)
            if self.metrics:
                self.metrics.latency("asr_ms", res.get("latency_ms", 0))
                if res.get("end_to_end_ms") is not None:
                    self.metrics.latency("asr_end_to_end_ms", res["end_to_end_ms"])
                self.metrics.gauge("asr_backlog_s", self.backlog_seconds())
            try:
                (seg.callback or self.on_caption)(res)
            except Exception:  # noqa: BLE001
                log.exception("caption callback failed")
