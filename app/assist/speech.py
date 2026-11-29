"""Prioritised, interruptible English/Hindi speech output.

* one utterance at a time (no overlap), a priority queue ordered by urgency
* a more urgent item (alert) interrupts a less urgent one that is playing
* stale ordinary items are dropped (only the newest scene description waits)
* repeat(): speak the last response again; volume and rate are adjustable
Engines (first that works per language): Piper (offline neural, en_US + hi_IN voices) -> Windows SAPI -> browser
(the UI speaks with the Web Speech API when the server has no voice for that language).
"""
from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .i18n import SCENE, CAPTION, IMPORTANT

log = logging.getLogger("visionassist.speech")


@dataclass(order=True)
class Utterance:
    priority: int
    seq: int
    text: str = field(compare=False)
    lang: str = field(compare=False, default="en")
    kind: str = field(compare=False, default="response")     # alert | response | scene | info
    created: float = field(compare=False, default_factory=time.monotonic)
    max_age: float = field(compare=False, default=30.0)


class PiperEngine:
    name = "piper"

    def __init__(self, voices_dir: Path, voice_names: dict[str, str]):
        from piper import PiperVoice  # noqa: F401
        self.dir, self.names = voices_dir, voice_names
        self._voices: dict = {}
        self._lock = threading.Lock()

    def path(self, lang: str) -> Path | None:
        name = self.names.get(lang)
        if not name:
            return None
        p = self.dir / f"{name}.onnx"
        return p if p.exists() and Path(str(p) + ".json").exists() else None

    def supports(self, lang: str) -> bool:
        return self.path(lang) is not None

    def synth(self, text: str, lang: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        from piper import PiperVoice
        with self._lock:
            if lang not in self._voices:
                self._voices[lang] = PiperVoice.load(str(self.path(lang)))
            voice = self._voices[lang]
            chunks = []
            sr = voice.config.sample_rate
            try:
                from piper import SynthesisConfig
                cfg = SynthesisConfig(length_scale=1.0 / max(rate, 0.3))
                gen = voice.synthesize(text, syn_config=cfg)
            except ImportError:
                gen = voice.synthesize(text)
            for ch in gen:
                arr = getattr(ch, "audio_float_array", None)
                if arr is None:
                    arr = ch.audio_int16_array.astype(np.float32) / 32768.0
                chunks.append(np.asarray(arr, dtype=np.float32))
                sr = getattr(ch, "sample_rate", sr)
        return (np.concatenate(chunks) if chunks else np.zeros(0, np.float32)), sr


class SapiEngine:
    """Windows System.Speech through the existing long-lived PowerShell worker (app/tts.py)."""
    name = "sapi"

    def __init__(self, tts_service):
        self.tts = tts_service
        self._langs: dict[str, bool] = {}

    def supports(self, lang: str) -> bool:
        if lang not in self._langs:
            try:
                self._langs[lang] = bool(self.tts.available and self.tts.voices(lang))
            except Exception:  # noqa: BLE001
                self._langs[lang] = False
        return self._langs[lang]

    def synth(self, text: str, lang: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        import io
        import wave
        data = self.tts.synthesize(text, lang=lang, rate=rate)
        with wave.open(io.BytesIO(data)) as w:
            sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            raw = w.readframes(w.getnframes())
        x = np.frombuffer(raw, dtype=np.int16 if width == 2 else np.uint8).astype(np.float32)
        x = x / 32768.0 if width == 2 else (x - 128) / 128.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, sr


class SoundDevicePlayer:
    def __init__(self):
        import sounddevice  # noqa: F401
        self._stop = threading.Event()

    def play(self, audio: np.ndarray, sr: int, volume: float, stop: threading.Event) -> bool:
        """Blocking playback; returns False if interrupted."""
        import sounddevice as sd
        sd.play(np.clip(audio * volume, -1, 1).astype(np.float32), sr)
        dur = len(audio) / sr
        t_end = time.monotonic() + dur + 0.2
        while time.monotonic() < t_end:
            if stop.wait(0.03):
                sd.stop()
                return False
        sd.stop()
        return True


class SpeechManager:
    def __init__(self, engines: list, player=None, publish: Callable[..., None] | None = None):
        self.engines = engines
        self.player = player
        self.publish = publish or (lambda *a, **k: None)
        self.volume = 1.0
        self.rate = 1.0
        self.enabled = True
        self._heap: list[Utterance] = []
        self._seq = itertools.count()
        self._cond = threading.Condition()
        self._interrupt = threading.Event()
        self._current: Utterance | None = None
        self.last_response: Utterance | None = None
        self.spoken = 0
        self.interrupted = 0
        self.dropped_stale = 0
        self.speaking_until = 0.0
        self._thread = threading.Thread(target=self._loop, name="speech", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ info
    def engine_for(self, lang: str):
        for e in self.engines:
            try:
                if e.supports(lang):
                    return e
            except Exception:  # noqa: BLE001
                continue
        return None

    def describe(self) -> dict:
        return {"engines": [e.name for e in self.engines], "player": bool(self.player),
                "en": getattr(self.engine_for("en"), "name", "browser"),
                "hi": getattr(self.engine_for("hi"), "name", "browser"),
                "volume": self.volume, "rate": self.rate, "enabled": self.enabled,
                "speaking": self._current.text if self._current else None,
                "queued": len(self._heap), "spoken": self.spoken, "interrupted": self.interrupted}

    @property
    def is_speaking(self) -> bool:
        return self._current is not None

    # ------------------------------------------------------------------ API
    def say(self, text: str, lang: str = "en", priority: int = SCENE, kind: str = "response", max_age: float = 30.0) -> None:
        text = " ".join((text or "").split())
        if not text or not self.enabled:
            return
        u = Utterance(priority, next(self._seq), text, lang, kind, max_age=max_age)
        with self._cond:
            if kind == "scene":           # only the newest scene description is worth waiting for
                before = len(self._heap)
                self._heap = [x for x in self._heap if x.kind != "scene"]
                self.dropped_stale += before - len(self._heap)
                heapq.heapify(self._heap)
            heapq.heappush(self._heap, u)
            cur = self._current
            if cur is not None and priority < cur.priority:
                self._interrupt.set()     # more urgent: cut the current utterance
            self._cond.notify()
        if kind in ("response", "scene", "ocr"):
            self.last_response = u

    def stop(self, clear: bool = True) -> None:
        with self._cond:
            if clear:
                self._heap.clear()
            if self._current is not None:
                self._interrupt.set()
        self.publish("speech_stop")

    def repeat(self) -> bool:
        u = self.last_response
        if not u:
            return False
        self.say(u.text, u.lang, priority=IMPORTANT, kind="repeat")
        return True

    # ------------------------------------------------------------------ worker
    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._heap:
                    self._cond.wait()
                u = heapq.heappop(self._heap)
                if time.monotonic() - u.created > u.max_age and u.kind not in ("alert",):
                    self.dropped_stale += 1
                    continue
                self._current = u
                self._interrupt.clear()
            try:
                self._speak(u)
            except Exception:  # noqa: BLE001
                log.exception("speech failed")
            finally:
                with self._cond:
                    self._current = None

    def _speak(self, u: Utterance) -> None:
        eng = self.engine_for(u.lang)
        if eng is None or self.player is None:
            # no server voice for this language: the browser speaks it (Web Speech API, e.g. Edge hi-IN voices)
            self.publish("speak", text=u.text, lang=u.lang, priority=u.priority, kind=u.kind, engine="browser")
            self.spoken += 1
            # approximate duration so ordering/priorities still hold
            dur = max(1.0, len(u.text) / 14.0 / max(self.rate, 0.3))
            self.speaking_until = time.monotonic() + dur
            if self._interrupt.wait(dur):
                self.interrupted += 1
                self.publish("speech_stop")
            return
        t0 = time.perf_counter()
        audio, sr = eng.synth(u.text, u.lang, self.rate)
        synth_ms = (time.perf_counter() - t0) * 1000
        if self._interrupt.is_set():
            self.interrupted += 1
            return
        self.publish("speak", text=u.text, lang=u.lang, priority=u.priority, kind=u.kind, engine=eng.name,
                     synth_ms=round(synth_ms))
        self.speaking_until = time.monotonic() + len(audio) / sr
        done = self.player.play(audio, sr, self.volume, self._interrupt)
        self.spoken += 1
        if not done:
            self.interrupted += 1
            if u.kind == "response" and u.max_age > 0:      # an answer cut by an alert is spoken again afterwards
                with self._cond:
                    heapq.heappush(self._heap, Utterance(u.priority, next(self._seq), u.text, u.lang, "response-again",
                                                         max_age=60.0))
                    self._cond.notify()
