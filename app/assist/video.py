"""Continuous camera capture and intelligent frame sampling (video pipeline only).

The capture thread reads every camera frame and keeps only the newest one in a single-slot buffer
(bounded queue of size 1, overflow policy = drop the oldest). Analysis threads pull the newest frame when *they*
are ready, so a slow model never stalls capture and stale frames are never analysed. Audio is not involved.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("visionassist.video")


class LatestFrame:
    """Single-slot frame buffer: put() overwrites, get() returns the newest (id, frame, ts)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.frame = None
        self.id = 0
        self.ts = 0.0
        self.dropped = 0          # frames overwritten before anyone looked at them (expected, by design)
        self._seen = 0

    def put(self, frame) -> None:
        with self._cond:
            if self.id != self._seen:
                self.dropped += 1
            self.frame, self.id, self.ts = frame, self.id + 1, time.monotonic()
            self._cond.notify_all()

    def peek(self):
        with self._lock:
            return self.id, self.frame, self.ts

    def get(self, after: int = -1, timeout: float = 1.0):
        with self._cond:
            if self.id <= after:
                self._cond.wait_for(lambda: self.id > after, timeout=timeout)
            self._seen = self.id
            return self.id, self.frame, self.ts


class CameraSource:
    def __init__(self, source: str = "0", width: int = 640, height: int = 480, metrics=None):
        self.source, self.width, self.height = source, width, height
        self.metrics = metrics
        self.slot = LatestFrame()
        self.running = False
        self.error: str | None = None
        self.description = ""
        self._thread: threading.Thread | None = None
        self._cap = None
        self._jpeg = (0, b"")
        self._jpeg_lock = threading.Lock()

    def _open(self):
        import cv2
        src = self.source.strip()
        if src.isdigit():
            idx = int(src)
            api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(idx, api)
            if not cap.isOpened() and os.name == "nt":
                cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Camera {idx} could not be opened. Check that a webcam is connected, not used by another app, "
                    "and allowed in Windows Settings > Privacy & security > Camera > 'Let desktop apps access your camera'.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.is_file = False
            self.description = f"camera {idx}"
        else:
            if not Path(src).exists():
                raise RuntimeError(f"Video file not found: {src}")
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file {src}")
            self.is_file = True
            self.description = f"file {Path(src).name} (looped, real-time pace)"
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError("The camera opened but returned no image (privacy shutter or permission blocked?).")
        self.slot.put(frame)
        return cap

    def start(self) -> None:
        self.error = None
        self._cap = self._open()
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="camera-capture", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import cv2
        cap = self._cap
        fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        period = 1.0 / fps if fps and fps > 1 else 0
        nxt = time.monotonic()
        fails = 0
        while self.running:
            ok, frame = cap.read()
            if not ok or frame is None:
                if self.is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fails += 1
                if fails > 50:
                    self.error = "Camera stopped delivering frames."
                    log.error(self.error)
                    break
                time.sleep(0.05)
                continue
            fails = 0
            if frame.shape[1] > self.width * 1.5:
                frame = cv2.resize(frame, (self.width, int(frame.shape[0] * self.width / frame.shape[1])))
            self.slot.put(frame)
            if self.metrics:
                self.metrics.tick("camera_fps")
            if period:
                nxt += period
                d = nxt - time.monotonic()
                if d > 0:
                    time.sleep(d)
                else:
                    nxt = time.monotonic()
        cap.release()
        self.running = False

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)

    def jpeg(self, quality: int = 70, max_age: float = 0.08) -> bytes:
        """Newest frame as JPEG for the preview (cached briefly so many viewers don't multiply work)."""
        import cv2
        with self._jpeg_lock:
            fid, frame, _ = self.slot.peek()
            if frame is None:
                return b""
            if fid != self._jpeg[0]:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    self._jpeg = (fid, buf.tobytes())
            return self._jpeg[1]


def small_gray(frame, size=(64, 48)) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def change_score(a: np.ndarray | None, b: np.ndarray) -> float:
    """0..1 visual change between two small grayscale frames (mean abs diff + histogram distance)."""
    if a is None:
        return 1.0
    mad = float(np.mean(np.abs(a - b)))
    ha, _ = np.histogram(a, bins=16, range=(0, 1))
    hb, _ = np.histogram(b, bins=16, range=(0, 1))
    hist = 0.5 * float(np.abs(ha / max(ha.sum(), 1) - hb / max(hb.sum(), 1)).sum())
    return min(1.0, 0.7 * mad * 4 + 0.3 * hist)


class FrameSampler:
    """Decides WHICH frames get expensive analysis. Pure logic (unit-tested), no threads.

    * detection: at most every ``detect_interval`` s (lightweight YOLO)
    * scene description (FastVLM): only when the view changed (pixel change score or a different set of
      detected objects/positions) and at least ``scene_min`` s since the last one; a slowly drifting
      scene is refreshed after ``scene_max`` s; an unchanged scene is never re-described.
    * OCR: every ``ocr_interval`` s when the view changed since the last OCR.
    """

    def __init__(self, detect_interval=1.0, scene_min=10.0, scene_max=60.0, change_threshold=0.10, ocr_interval=12.0):
        self.detect_interval, self.scene_min, self.scene_max = detect_interval, scene_min, scene_max
        self.change_threshold, self.ocr_interval = change_threshold, ocr_interval
        self.last_detect = -1e9
        self.last_scene = -1e9
        self.last_ocr = -1e9
        self.scene_ref: np.ndarray | None = None
        self.ocr_ref: np.ndarray | None = None
        self.scene_sig = None
        self.frames_seen = 0
        self.frames_analysed = 0

    def should_detect(self, now: float) -> bool:
        self.frames_seen += 1
        if now - self.last_detect >= self.detect_interval:
            self.last_detect = now
            self.frames_analysed += 1
            return True
        return False

    def scene_decision(self, now: float, gray: np.ndarray, sig) -> tuple[bool, str, float]:
        score = change_score(self.scene_ref, gray)
        since = now - self.last_scene
        if since < self.scene_min:
            return False, "min-interval", score
        if self.scene_ref is None:
            return True, "first", score
        objects_changed = sig is not None and self.scene_sig is not None and sig != self.scene_sig
        if score >= self.change_threshold:
            return True, "visual-change", score
        if objects_changed:
            return True, "objects-changed", score
        if since >= self.scene_max and score >= self.change_threshold / 3:
            return True, "refresh", score
        return False, "unchanged", score

    def mark_scene(self, now: float, gray: np.ndarray, sig) -> None:
        self.last_scene, self.scene_ref, self.scene_sig = now, gray, sig

    def ocr_decision(self, now: float, gray: np.ndarray) -> bool:
        if now - self.last_ocr < self.ocr_interval:
            return False
        return change_score(self.ocr_ref, gray) >= self.change_threshold / 2

    def mark_ocr(self, now: float, gray: np.ndarray) -> None:
        self.last_ocr, self.ocr_ref = now, gray


def probe_cameras(max_index: int = 3) -> list[dict]:
    import cv2
    out = []
    for i in range(max_index):
        api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(i, api)
        ok = cap.isOpened()
        got = False
        shape = None
        if ok:
            got, fr = cap.read()
            shape = list(fr.shape[:2]) if got and fr is not None else None
        cap.release()
        if ok:
            out.append({"index": i, "opened": True, "frame": bool(got), "shape": shape})
    return out
