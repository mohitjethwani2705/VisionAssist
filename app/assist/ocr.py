"""OCR with EasyOCR (Latin + Devanagari), script-based language identification."""
from __future__ import annotations

import re
import time
from pathlib import Path

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")


def script_language(text: str) -> str:
    """'hi' if mostly Devanagari, 'en' if mostly Latin letters, else 'unknown'. (Script, not true language id.)"""
    d, l = len(DEVANAGARI.findall(text)), len(LATIN.findall(text))
    if d == 0 and l == 0:
        return "unknown"
    return "hi" if d >= l else "en"


def clean_lines(results, min_conf: float = 0.4) -> list[dict]:
    """EasyOCR results [(box, text, conf)] -> reading-order lines with confidence filter."""
    items = []
    for box, text, conf in results:
        text = " ".join(str(text).split())
        if conf < min_conf or len(text.replace(" ", "")) < 2:
            continue
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append({"text": text, "conf": round(float(conf), 2), "y": min(ys), "x": min(xs),
                      "h": max(ys) - min(ys)})
    items.sort(key=lambda r: (round(r["y"] / max(r["h"], 1) / 1.5), r["x"]))
    return items


class EasyOCRReader:
    def __init__(self, models_dir: Path, gpu: bool = False, langs: tuple[str, ...] = ("hi", "en")):
        import easyocr
        store = models_dir / "easyocr"
        self.reader = easyocr.Reader(list(langs), gpu=gpu, model_storage_directory=str(store),
                                     user_network_directory=str(store / "user_network"),
                                     download_enabled=False, verbose=False)
        if not gpu:                       # CPU inference must be float32 whatever the default dtype was at load time
            for net in (getattr(self.reader, "detector", None), getattr(self.reader, "recognizer", None)):
                if net is not None and hasattr(net, "float"):
                    net.float()

    def read(self, frame_bgr, max_width: int = 960) -> dict:
        import cv2
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        if w > max_width:
            frame_bgr = cv2.resize(frame_bgr, (max_width, int(h * max_width / w)))
        lines = clean_lines(self.reader.readtext(frame_bgr))
        text = " ".join(l["text"] for l in lines)
        return {"text": text, "lines": lines, "language": script_language(text),
                "latency_ms": (time.perf_counter() - t0) * 1000}
