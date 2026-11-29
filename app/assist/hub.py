"""Model hub: every model is loaded once (lazily or by background preload) and reused; per-model status/errors."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger("visionassist.hub")

# transformers' from_pretrained (FastVLM, MarianMT) temporarily changes torch's *process-wide* default dtype
# (FastVLM's builder forces float16). A model built in another thread at the same moment would get float16 weights
# ("Input type (float) and bias type (Half)"). All model construction therefore goes through this lock.
TORCH_LOAD_LOCK = threading.RLock()


class ModelSlot:
    def __init__(self, name: str, loader: Callable[[], object], description: str = ""):
        self.name, self.loader, self.description = name, loader, description
        self.obj = None
        self.state = "idle"          # idle | loading | ready | error
        self.error: str | None = None
        self.load_s: float | None = None
        self._lock = threading.Lock()

    def get(self):
        if self.obj is not None:
            return self.obj
        with self._lock:
            if self.obj is not None:
                return self.obj
            self.state, self.error = "loading", None
            t0 = time.time()
            try:
                with TORCH_LOAD_LOCK:
                    self.obj = self.loader()
                self.state, self.load_s = "ready", round(time.time() - t0, 1)
                log.info("%s ready in %.1fs", self.name, self.load_s)
            except Exception as exc:  # noqa: BLE001
                self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
                log.error("%s failed to load: %s", self.name, self.error)
                raise
        return self.obj

    def try_get(self):
        try:
            return self.get()
        except Exception:  # noqa: BLE001
            return None

    def status(self) -> dict:
        return {"state": self.state, "error": self.error, "load_s": self.load_s, "description": self.description}


class ModelHub:
    def __init__(self):
        self.slots: dict[str, ModelSlot] = {}

    def add(self, name: str, loader: Callable[[], object], description: str = "") -> ModelSlot:
        self.slots[name] = ModelSlot(name, loader, description)
        return self.slots[name]

    def __getitem__(self, name: str) -> ModelSlot:
        return self.slots[name]

    def preload(self, names: list[str]) -> None:
        def run():
            for n in names:
                if n in self.slots:
                    self.slots[n].try_get()
        threading.Thread(target=run, name="model-preload", daemon=True).start()

    def status(self) -> dict:
        return {n: s.status() for n, s in self.slots.items()}
