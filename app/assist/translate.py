"""English <-> Hindi machine translation with MarianMT (Helsinki-NLP opus-mt), loaded lazily, cached."""
from __future__ import annotations

import collections
import logging
import re
import threading
import time
from pathlib import Path

log = logging.getLogger("visionassist.translate")
_SENT = re.compile(r"(?<=[.!?।])\s+")


class Translator:
    def __init__(self, models_dir: Path, en_hi: str, hi_en: str, device: str = "cpu"):
        self.dir = models_dir / "hf"
        self.names = {("en", "hi"): en_hi, ("hi", "en"): hi_en}
        self.device = device
        self._models: dict = {}
        self._lock = threading.Lock()
        self._cache: "collections.OrderedDict[tuple, str]" = collections.OrderedDict()
        self.errors: dict = {}
        self.last_ms = 0.0

    def available(self, src: str, dst: str) -> bool:
        return (src, dst) in self._models or self._local_path(src, dst) is not None

    def _local_path(self, src: str, dst: str) -> Path | None:
        name = self.names.get((src, dst))
        if not name:
            return None
        p = self.dir / name.replace("/", "--")
        return p if (p / "config.json").exists() else None

    def _load(self, src: str, dst: str):
        key = (src, dst)
        if key in self._models:
            return self._models[key]
        from transformers import MarianMTModel, MarianTokenizer
        path = self._local_path(src, dst)
        if path is None:
            raise FileNotFoundError(f"translation model {self.names.get(key)} not downloaded (run scripts/download_models.py)")
        tok = MarianTokenizer.from_pretrained(str(path))
        model = MarianMTModel.from_pretrained(str(path)).to(self.device).eval()
        self._models[key] = (tok, model)
        return self._models[key]

    def translate(self, text: str, src: str, dst: str) -> str:
        text = (text or "").strip()
        if not text or src == dst:
            return text
        key = (text, src, dst)
        if key in self._cache:
            return self._cache[key]
        import torch
        t0 = time.perf_counter()
        with self._lock:
            tok, model = self._load(src, dst)
            sents = [s for s in _SENT.split(text) if s.strip()] or [text]
            batch = tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            with torch.inference_mode():
                out = model.generate(**batch, max_new_tokens=200, num_beams=2)
            res = " ".join(tok.batch_decode(out, skip_special_tokens=True)).strip()
        self.last_ms = (time.perf_counter() - t0) * 1000
        self._cache[key] = res
        while len(self._cache) > 300:
            self._cache.popitem(last=False)
        return res

    def safe(self, text: str, src: str, dst: str) -> tuple[str, bool]:
        """(translated_text, ok). Falls back to the source text if the model is unavailable."""
        try:
            return self.translate(text, src, dst), True
        except Exception as exc:  # noqa: BLE001
            self.errors[(src, dst)] = str(exc)
            log.warning("translation %s->%s failed: %s", src, dst, exc)
            return text, False
