"""Lossless audio buffering.

The microphone callback pushes every block into an unbounded hand-off queue (never drops). A single writer thread
moves blocks into a large circular buffer indexed by an absolute sample counter. Each consumer (ASR, sound events,
push-to-talk) owns a cursor and reads *every* sample from its cursor forward. A consumer that falls further behind
than the buffer capacity loses data; that is detected and counted (``overrun_samples``) and reported, never silent.
With the default 120 s capacity that only happens if a model stalls for two minutes.
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np


class AudioRingBuffer:
    def __init__(self, sample_rate: int = 16000, seconds: float = 120.0):
        self.sr = sample_rate
        self.capacity = int(sample_rate * seconds)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._written = 0                       # absolute number of samples ever written
        self._cond = threading.Condition()
        self.closed = False
        self._stamps: collections.deque = collections.deque(maxlen=4000)   # (abs_end, monotonic time)
        self.started_at = time.monotonic()

    # ------------------------------------------------------------------ writer
    def write(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        n = len(block)
        if n == 0:
            return
        skipped = 0
        if n > self.capacity:                   # absurd block: keep its tail, but account for every sample
            skipped = n - self.capacity
            block, n = block[-self.capacity:], self.capacity
        with self._cond:
            self._written += skipped
            start = self._written % self.capacity
            end = start + n
            if end <= self.capacity:
                self._buf[start:end] = block
            else:
                k = self.capacity - start
                self._buf[start:] = block[:k]
                self._buf[: n - k] = block[k:]
            self._written += n
            self._stamps.append((self._written, time.monotonic()))
            self._cond.notify_all()

    def time_of(self, sample: int) -> float | None:
        """Monotonic time at which absolute sample index ``sample`` arrived (block resolution)."""
        with self._cond:
            for end, ts in self._stamps:
                if end >= sample:
                    return ts
        return None

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()

    # ------------------------------------------------------------------ readers
    @property
    def written(self) -> int:
        return self._written

    def oldest(self) -> int:
        return max(0, self._written - self.capacity)

    def read(self, start: int, end: int) -> tuple[np.ndarray, int]:
        """Copy absolute samples [start, end). Returns (samples, lost) where lost = samples already overwritten."""
        with self._cond:
            end = min(end, self._written)
            lost = 0
            oldest = self.oldest()
            if start < oldest:
                lost = oldest - start
                start = oldest
            if end <= start:
                return np.zeros(0, dtype=np.float32), lost
            a, b = start % self.capacity, end % self.capacity
            if a < b or (end - start) == 0:
                out = self._buf[a:b].copy()
            else:
                out = np.concatenate([self._buf[a:], self._buf[:b]])
            return out, lost

    def wait_for(self, target: int, timeout: float) -> bool:
        """Block until at least ``target`` samples have been written (or timeout / close)."""
        with self._cond:
            if self._written >= target:
                return True
            self._cond.wait_for(lambda: self._written >= target or self.closed, timeout=timeout)
            return self._written >= target


class Cursor:
    """A consumer's read position. Reads windows of ``window`` samples advancing by ``hop`` (overlap = window-hop)."""

    def __init__(self, ring: AudioRingBuffer, name: str, start: int | None = None):
        self.ring, self.name = ring, name
        self.pos = ring.written if start is None else start
        self.overrun_samples = 0
        self.consumed = 0

    def backlog(self) -> int:
        return self.ring.written - self.pos

    def take(self, n: int, timeout: float = 0.5) -> np.ndarray | None:
        """Next n contiguous samples (every sample exactly once). None on timeout."""
        if not self.ring.wait_for(self.pos + n, timeout):
            return None
        data, lost = self.ring.read(self.pos, self.pos + n)
        if lost:                                  # fell behind further than the capacity: count it, resync
            self.overrun_samples += lost
            self.pos += lost
            data, _ = self.ring.read(self.pos, self.pos + n)
        self.pos += len(data)
        self.consumed += len(data)
        return data

    def take_available(self, max_n: int | None = None) -> np.ndarray:
        end = self.ring.written if max_n is None else min(self.ring.written, self.pos + max_n)
        data, lost = self.ring.read(self.pos, end)
        self.overrun_samples += lost
        self.pos += lost + len(data)
        self.consumed += len(data)
        return data
