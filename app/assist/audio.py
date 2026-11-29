"""Continuous audio capture into the lossless ring buffer.

The PortAudio callback only copies the block into an unbounded SimpleQueue (no locks, no model work, never drops).
A writer thread moves blocks into the ring buffer. Video frame skipping has no influence here at all.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .ringbuffer import AudioRingBuffer

log = logging.getLogger("visionassist.audio")


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_wav(path: str | Path, sr: int = 16000) -> np.ndarray:
    """Mono float32 at ``sr`` from a PCM WAV file (stdlib only)."""
    with wave.open(str(path), "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        x = (x - 128) / 128.0
    else:
        x /= float(np.iinfo(dtype).max)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return _resample(x, rate, sr)


class AudioSource:
    """Base: owns the hand-off queue and the writer thread."""

    def __init__(self, ring: AudioRingBuffer, metrics=None):
        self.ring, self.metrics = ring, metrics
        self._q: "queue.SimpleQueue[np.ndarray | None]" = queue.SimpleQueue()
        self._writer: threading.Thread | None = None
        self.running = False
        self.error: str | None = None
        self.driver_overflows = 0
        self.blocks = 0
        self.level_db = -120.0
        self.silent_since: float | None = None
        self.description = ""

    def _writer_loop(self) -> None:
        while True:
            block = self._q.get()
            if block is None:
                break
            self.ring.write(block)
            self.blocks += 1
            rms = float(np.sqrt(np.mean(block * block))) if len(block) else 0.0
            self.level_db = 20 * np.log10(rms + 1e-9)
            if rms == 0.0:
                self.silent_since = self.silent_since or time.time()
            else:
                self.silent_since = None
            if self.metrics:
                self.metrics.gauge("audio_level_db", round(self.level_db, 1))
                self.metrics.gauge("audio_handoff_queue", self._q.qsize())

    def _start_writer(self) -> None:
        self._writer = threading.Thread(target=self._writer_loop, name="audio-writer", daemon=True)
        self._writer.start()

    def stop(self) -> None:
        self.running = False
        self._q.put(None)

    @property
    def digital_silence(self) -> bool:
        """True if the device delivered exact zeros for >3 s (typical when Windows privacy blocks the mic)."""
        return self.silent_since is not None and time.time() - self.silent_since > 3


class MicrophoneSource(AudioSource):
    def __init__(self, ring: AudioRingBuffer, device: str = "", block_seconds: float = 0.1, metrics=None):
        super().__init__(ring, metrics)
        self.device_spec = device
        self.block_seconds = block_seconds
        self._stream = None
        self._native_sr = ring.sr

    def _resolve_device(self):
        if not self.device_spec:
            return None
        if self.device_spec.isdigit():
            return int(self.device_spec)
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and self.device_spec.lower() in d["name"].lower():
                return i
        return None

    def start(self) -> None:
        import sounddevice as sd
        dev = self._resolve_device()
        sr = self.ring.sr
        try:
            sd.check_input_settings(device=dev, samplerate=sr, channels=1, dtype="float32")
        except Exception:  # noqa: BLE001  device cannot do 16 kHz natively: capture native rate and resample
            info = sd.query_devices(dev, "input")
            sr = int(info["default_samplerate"])
        self._native_sr = sr
        target = self.ring.sr

        def callback(indata, frames, time_info, status):  # PortAudio thread: copy and hand off only
            if status and status.input_overflow:
                self.driver_overflows += 1
            block = indata[:, 0].copy()
            if sr != target:
                block = _resample(block, sr, target)
            self._q.put(block)

        self._start_writer()
        self._stream = sd.InputStream(device=dev, samplerate=sr, channels=1, dtype="float32",
                                      blocksize=int(sr * self.block_seconds), callback=callback)
        self._stream.start()
        info = sd.query_devices(self._stream.device, "input")
        self.description = f"{info['name']} @ {sr} Hz" + (f" (resampled to {target})" if sr != target else "")
        self.running = True
        log.info("microphone started: %s", self.description)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        super().stop()


class FileAudioSource(AudioSource):
    """Feeds a WAV file in real time (or faster) as if it were a microphone. Used for tests and demos."""

    def __init__(self, ring: AudioRingBuffer, path: str | Path | None = None, samples: np.ndarray | None = None,
                 speed: float = 1.0, loop: bool = False, block_seconds: float = 0.1, metrics=None,
                 tail_silence: float = 1.0):
        super().__init__(ring, metrics)
        self.samples = samples if samples is not None else load_wav(path, ring.sr)
        if tail_silence:
            self.samples = np.concatenate([self.samples, np.zeros(int(ring.sr * tail_silence), np.float32)])
        self.speed, self.loop, self.block = speed, loop, int(ring.sr * block_seconds)
        self.description = f"file {path}" if path else "synthetic audio"
        self.finished = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._start_writer()
        self.running = True
        self._thread = threading.Thread(target=self._run, name="audio-file", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = self.block / self.ring.sr / max(self.speed, 1e-6)
        nxt = time.monotonic()
        while self.running:
            for i in range(0, len(self.samples), self.block):
                if not self.running:
                    break
                self._q.put(self.samples[i:i + self.block].astype(np.float32))
                nxt += period
                delay = nxt - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            if not self.loop:
                break
        self.finished.set()


def list_input_devices() -> list[dict]:
    try:
        import sounddevice as sd
        default_in = sd.default.device[0] if sd.default.device else None
        out = []
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                out.append({"index": i, "name": d["name"], "default": i == default_in,
                            "samplerate": d["default_samplerate"],
                            "hostapi": sd.query_hostapis(d["hostapi"])["name"]})
        return out
    except Exception as exc:  # noqa: BLE001
        return [{"error": f"{type(exc).__name__}: {exc}"}]
