"""Cross-modal alert prioritisation with confidence thresholds, cooldowns and duplicate suppression.

Priority (lower = more urgent): 1 critical emergency, 2 immediate hazard, 3 important sound, 4 scene, 5 caption.
The manager never produces "you are safe" messages: absence of alerts is not reported as safety.
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Callable

from .i18n import PRIORITY_NAMES


@dataclass
class Alert:
    key: str                    # dedup key, e.g. "sound:horn" or "vision:obstacle"
    priority: int
    source: str                 # "audio" | "vision"
    banner: dict                # {"en": ..., "hi": ...}
    text: dict
    spoken: dict
    icon: str = "⚠️"
    confidence: float = 1.0
    ts: float = field(default_factory=time.time)
    detected_at_audio_s: float | None = None   # position in the audio stream (seconds since start)
    latency_ms: float | None = None
    count: int = 1

    def as_dict(self, lang: str) -> dict:
        d = asdict(self)
        d["priority_name"] = PRIORITY_NAMES.get(self.priority, str(self.priority))
        d["banner_text"] = self.banner.get(lang) or self.banner.get("en")
        d["description"] = self.text.get(lang) or self.text.get("en")
        return d


class AlertManager:
    def __init__(self, default_cooldown: float = 8.0, history: int = 200, clock: Callable[[], float] = time.time):
        self.default_cooldown = default_cooldown
        self.clock = clock
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self.history: collections.deque[Alert] = collections.deque(maxlen=history)
        self.suppressed = 0
        self.listeners: list[Callable[[Alert], None]] = []

    def raise_alert(self, alert: Alert, cooldown: float | None = None, min_confidence: float = 0.0) -> bool:
        """Returns True if the alert was emitted, False if suppressed (low confidence / cooldown duplicate)."""
        if alert.confidence < min_confidence:
            self.suppressed += 1
            return False
        cd = self.default_cooldown if cooldown is None else cooldown
        now = self.clock()
        with self._lock:
            last = self._last.get(alert.key)
            if last is not None and now - last < cd:
                self.suppressed += 1
                # fold into the previous entry so the history shows it continued
                for prev in reversed(self.history):
                    if prev.key == alert.key:
                        prev.count += 1
                        break
                return False
            self._last[alert.key] = now
            alert.ts = now
            self.history.append(alert)
        for fn in list(self.listeners):
            try:
                fn(alert)
            except Exception:  # noqa: BLE001
                pass
        return True

    def recent(self, n: int = 50) -> list[Alert]:
        with self._lock:
            return list(self.history)[-n:]

    def reset(self) -> None:
        with self._lock:
            self._last.clear()
            self.history.clear()
            self.suppressed = 0
