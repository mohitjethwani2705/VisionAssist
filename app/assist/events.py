"""Thread-safe event bus: worker threads publish, websocket clients consume via asyncio queues."""
from __future__ import annotations

import asyncio
import collections
import itertools
import threading
import time


class EventBus:
    def __init__(self, history: int = 300):
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()
        self._seq = itertools.count(1)
        self.history: collections.deque = collections.deque(maxlen=history)
        self.sync_listeners: list = []          # callables(event) for tests / logging

    def publish(self, _type: str, /, **data) -> dict:
        ev = {"id": next(self._seq), "ts": time.time(), **data, "type": _type}
        if _type not in ("partial", "metrics", "status"):
            self.history.append(ev)
        with self._lock:
            subs = list(self._subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._put, q, ev)
            except RuntimeError:                # loop closed
                self.unsubscribe(q)
        for fn in list(self.sync_listeners):
            try:
                fn(ev)
            except Exception:  # noqa: BLE001
                pass
        return ev

    @staticmethod
    def _put(q: asyncio.Queue, ev: dict) -> None:
        if q.full():                            # slow UI client: drop its oldest *UI* message (pipelines unaffected)
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(ev)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [(l, s) for (l, s) in self._subs if s is not q]
