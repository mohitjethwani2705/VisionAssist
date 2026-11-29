"""Rolling latency / throughput metrics and system resource sampling."""
from __future__ import annotations

import collections
import statistics
import threading
import time


class Rolling:
    def __init__(self, size: int = 200):
        self.values: collections.deque = collections.deque(maxlen=size)
        self.count = 0
        self.last = None

    def add(self, v: float) -> None:
        self.values.append(float(v))
        self.count += 1
        self.last = float(v)

    def summary(self) -> dict:
        vals = list(self.values)
        if not vals:
            return {"count": self.count, "last": None, "mean": None, "p50": None, "p95": None, "max": None}
        s = sorted(vals)
        p = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]  # noqa: E731
        return {"count": self.count, "last": round(self.last, 1), "mean": round(statistics.fmean(vals), 1),
                "p50": round(p(0.5), 1), "p95": round(p(0.95), 1), "max": round(s[-1], 1)}


class Rate:
    """Events per second over a sliding window."""

    def __init__(self, window: float = 5.0):
        self.window = window
        self.stamps: collections.deque = collections.deque()
        self.lock = threading.Lock()

    def tick(self, now: float | None = None) -> None:
        now = now or time.monotonic()
        with self.lock:
            self.stamps.append(now)
            self._trim(now)

    def _trim(self, now: float) -> None:
        while self.stamps and now - self.stamps[0] > self.window:
            self.stamps.popleft()

    def value(self) -> float:
        now = time.monotonic()
        with self.lock:
            self._trim(now)
            return round(len(self.stamps) / self.window, 2)


class Metrics:
    """Named latency series (milliseconds), rates and counters. Thread-safe enough for monitoring."""

    def __init__(self):
        self.lat: dict[str, Rolling] = collections.defaultdict(Rolling)
        self.rates: dict[str, Rate] = collections.defaultdict(Rate)
        self.counters: dict[str, int] = collections.defaultdict(int)
        self.gauges: dict[str, object] = {}
        self._proc = None
        self.started = time.time()

    def latency(self, name: str, ms: float) -> None:
        self.lat[name].add(ms)

    def tick(self, name: str) -> None:
        self.rates[name].tick()

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def gauge(self, name: str, value) -> None:
        self.gauges[name] = value

    def system(self) -> dict:
        out = {"cpu_percent": None, "process_cpu_percent": None, "process_rss_mb": None, "ram_percent": None,
               "gpu": "n/a (no CUDA device; Intel integrated graphics are not used by PyTorch)"}
        try:
            import psutil
            if self._proc is None:
                self._proc = psutil.Process()
                self._proc.cpu_percent(None)
            out["cpu_percent"] = psutil.cpu_percent(None)
            out["process_cpu_percent"] = round(self._proc.cpu_percent(None) / (psutil.cpu_count() or 1), 1)
            out["process_rss_mb"] = round(self._proc.memory_info().rss / 1024 ** 2)
            out["ram_percent"] = psutil.virtual_memory().percent
        except Exception:  # noqa: BLE001
            pass
        try:
            import torch
            if torch.cuda.is_available():
                out["gpu"] = {
                    "name": torch.cuda.get_device_name(0),
                    "allocated_mb": round(torch.cuda.memory_allocated() / 1024 ** 2),
                    "reserved_mb": round(torch.cuda.memory_reserved() / 1024 ** 2),
                }
                try:
                    out["gpu"]["utilization_percent"] = torch.cuda.utilization()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        return out

    def snapshot(self) -> dict:
        return {
            "uptime_s": round(time.time() - self.started),
            "latency_ms": {k: v.summary() for k, v in list(self.lat.items())},
            "rates_per_s": {k: v.value() for k, v in list(self.rates.items())},
            "counters": dict(self.counters),
            "gauges": dict(self.gauges),
            "system": self.system(),
        }
