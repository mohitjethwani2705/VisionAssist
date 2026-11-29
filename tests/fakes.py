"""Test doubles: no model weights, camera or microphone needed."""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from app.assist.detector import Detection, make_detection
from app.assist.video import LatestFrame


class FakeVLMService:
    """Mimics app.model_service.FastVLMService: priority queue, one worker, slow 'inference'."""

    def __init__(self, delay: float = 2.0, text: str = "A person is standing ahead. A chair is on the left."):
        self.state, self.error, self.delay, self.text = "ready", None, delay, text
        self.calls: list[str] = []
        self._lock = threading.Lock()

    @property
    def ready(self):
        return self.state == "ready"

    def submit(self, image, prompt, *, max_new_tokens, priority=1, on_partial=None, image_size=0):
        task = SimpleNamespace(cancel=threading.Event(), future=Future(), prompt=prompt)

        def run():
            with self._lock:                       # one inference at a time, like the real worker
                self.calls.append(prompt)
                t_end = time.monotonic() + self.delay
                while time.monotonic() < t_end:
                    if task.cancel.is_set():
                        break
                    time.sleep(0.01)
                txt = "Yes, a chair is visible on your left." if "asks" in prompt else self.text
                task.future.set_result(SimpleNamespace(text=txt, cancelled=task.cancel.is_set(), inference_ms=self.delay * 1000,
                                                       ttft_ms=100.0, encoder_ms=50.0, visual_tokens=256, new_tokens=12))
        threading.Thread(target=run, daemon=True).start()
        return task


class FakeCamera:
    def __init__(self, fps: float = 30.0, size=(480, 640)):
        self.slot = LatestFrame()
        self.fps, self.size = fps, size
        self.running = False
        self.error = None
        self.description = "fake camera"
        self.frames = 0

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        rng = np.random.default_rng(0)
        while self.running:
            f = np.full((*self.size, 3), (self.frames // 60) * 40 % 255, np.uint8)
            f[:10, :10] = rng.integers(0, 255, (10, 10, 3))
            self.slot.put(f)
            self.frames += 1
            time.sleep(1 / self.fps)

    def stop(self):
        self.running = False

    def jpeg(self):
        return b""


class FakeDetector:
    def __init__(self, dets=None, delay=0.02):
        self.delay = delay
        self.dets = dets if dets is not None else [
            make_detection("person", 0.9, 280, 50, 360, 470, 640, 480),
            make_detection("chair", 0.8, 20, 200, 150, 400, 640, 480),
        ]

    def detect(self, frame):
        time.sleep(self.delay)
        return list(self.dets), self.delay * 1000


class FakeTagger:
    """Returns 'siren' for windows whose mean amplitude is high, else silence."""

    def __init__(self, delay=0.01):
        from app.assist.i18n import SOUND_EVENTS
        self.labels = ["Speech", "Siren", "Doorbell", "Vehicle horn, car horn, honking", "Silence"]
        self.index = {n: i for i, n in enumerate(self.labels)}
        self.speech_idx = [0]
        self.event_idx = {ev.key: [self.index[n] for n in ev.labels if n in self.index] for ev in SOUND_EVENTS}
        self.delay = delay
        self.windows = 0

    def predict(self, windows):
        windows = np.atleast_2d(windows)
        time.sleep(self.delay * len(windows))
        self.windows += len(windows)
        out = np.zeros((len(windows), len(self.labels)), np.float32)
        for i, w in enumerate(windows):
            amp = float(np.abs(w).mean())
            if amp > 0.2:
                out[i, 1] = 0.9
            out[i, 4] = 0.5
        return out

    def top(self, probs, k=5):
        idx = np.argsort(-probs)[:k]
        return [(self.labels[i], float(probs[i])) for i in idx]


class FakeASR:
    def __init__(self, text="please come here", delay=0.05):
        self.text, self.delay, self.calls = text, delay, 0

    def transcribe(self, audio, language="auto"):
        time.sleep(self.delay)
        self.calls += 1
        return {"text": self.text, "language": "en", "language_probability": 0.99, "latency_ms": self.delay * 1000,
                "audio_s": len(audio) / 16000}


class FakePlayer:
    def __init__(self):
        self.played: list = []

    def play(self, audio, sr, volume, stop):
        self.played.append(len(audio))
        end = time.monotonic() + len(audio) / sr
        while time.monotonic() < end:
            if stop.wait(0.01):
                return False
        return True


class FakeEngine:
    name = "fake"

    def __init__(self, langs=("en", "hi"), seconds_per_char=0.01):
        self.langs, self.spc = langs, seconds_per_char
        self.texts: list = []

    def supports(self, lang):
        return lang in self.langs

    def synth(self, text, lang, rate=1.0):
        self.texts.append((text, lang))
        return np.zeros(int(16000 * self.spc * len(text)), np.float32), 16000


def tone(seconds: float, amp: float, sr: int = 16000, freq: float = 900.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
