"""Analysis jobs: one uploaded image or video -> a progressive stream of real FastVLM descriptions."""
from __future__ import annotations

import io
import logging
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from .config import Settings
from .model_service import FastVLMService

log = logging.getLogger("visionassist.jobs")


@dataclass
class Event:
    id: int
    name: str
    data: dict


class Job:
    def __init__(self, svc: FastVLMService, cfg: Settings, *, kind: str, path: Path, filename: str,
                 interval: float, prompt: str, max_new_tokens: int):
        self.id = uuid.uuid4().hex[:12]
        self.svc, self.cfg = svc, cfg
        self.kind, self.path, self.filename = kind, path, filename
        self.interval, self.prompt, self.max_new_tokens = interval, prompt, max_new_tokens
        self.created = time.time()
        self.state = "queued"           # queued | running | paused | stopped | completed | error
        self.error: Optional[str] = None
        self.total = 1
        self.processed = 0
        self.duration = 0.0
        self.results: list[dict] = []
        self.thumbs: dict[int, bytes] = {}
        self.events: list[Event] = []
        self.partial: Optional[dict] = None
        self._pv = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._run = threading.Event()   # set = running, cleared = paused
        self._run.set()
        self._current = None
        self._thread = threading.Thread(target=self._main, name=f"job-{self.id}", daemon=True)

    # ------------------------------------------------------------------ plumbing
    @property
    def finished(self) -> bool:
        return self.state in ("stopped", "completed", "error")

    def start(self) -> None:
        self._thread.start()

    def emit(self, name: str, **data) -> None:
        with self._cond:
            self.events.append(Event(len(self.events), name, data))
            self._cond.notify_all()

    def set_state(self, state: str, message: str = "") -> None:
        if self._stop.is_set() and state in ("running", "paused", "completed"):
            return  # a stopped job never comes back to life
        self.state = state
        self.emit("status", state=state, message=message, processed=self.processed, total=self.total,
                  duration=self.duration)

    def wait(self, cursor: int, pv: int, timeout: float):
        with self._cond:
            if len(self.events) <= cursor and self._pv <= pv:
                self._cond.wait(timeout)
            return self.events[cursor:], (self.partial if self._pv > pv else None), self._pv

    def snapshot(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "filename": self.filename, "state": self.state,
            "error": self.error, "processed": self.processed, "total": self.total,
            "interval": self.interval, "duration": self.duration, "results": self.results,
        }

    # ------------------------------------------------------------------ controls
    def pause(self) -> None:
        if self.state == "running":
            self._run.clear()
            self.set_state("paused", "Analysis paused. The frame already being analysed will still finish.")

    def resume(self) -> None:
        if self.state == "paused":
            self.set_state("running", "Analysis resumed")
            self._run.set()

    def stop(self) -> None:
        if self.finished:
            return
        self._stop.set()
        self._run.set()
        if self._current is not None:
            self._current.cancel.set()
        # Report "stopped" right away; the frame in flight is cancelled and its result discarded.
        self.set_state("stopped", "Stopped")

    def _gate(self) -> bool:
        while not self._run.wait(0.2):
            if self._stop.is_set():
                return False
        return not self._stop.is_set()

    # ------------------------------------------------------------------ work
    def _main(self) -> None:
        try:
            if self.kind == "image":
                self._run_image()
            else:
                self._run_video()
        except Exception as exc:  # noqa: BLE001
            log.exception("job failed")
            self.error = f"{type(exc).__name__}: {exc}"
            self.emit("error", message=self.error, fatal=True)
            self.set_state("error", self.error)
        finally:
            self.emit("done", state=self.state, processed=self.processed, total=self.total)
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass

    def _describe(self, index: int, t: float, img: Image.Image) -> bool:
        """Run one frame through FastVLM. Returns False if the job should end."""
        thumb = img.copy()
        thumb.thumbnail((240, 240))
        buf = io.BytesIO()
        thumb.convert("RGB").save(buf, "JPEG", quality=72)
        self.thumbs[index] = buf.getvalue()

        def on_partial(text: str) -> None:
            with self._cond:
                self._pv += 1
                self.partial = {"index": index, "t": t, "text": text, "v": self._pv}
                self._cond.notify_all()

        task = self.svc.submit(img, self.prompt, max_new_tokens=self.max_new_tokens,
                               priority=1 if self.kind == "video" else 0, on_partial=on_partial)
        self._current = task
        res = task.future.result()
        self._current = None
        if res is None or res.cancelled or self._stop.is_set():
            return False
        self.processed += 1
        item = {
            "index": index, "t": round(t, 2), "text": res.text, "truncated": res.truncated,
            "inference_ms": round(res.inference_ms), "encoder_ms": round(res.encoder_ms),
            "ttft_ms": round(res.ttft_ms), "new_tokens": res.new_tokens,
            "tokens_per_s": round(res.tokens_per_s, 1), "visual_tokens": res.visual_tokens,
            "processed": self.processed, "total": self.total,
        }
        self.results.append(item)
        with self._cond:
            self.partial = None
        self.emit("result", **item)
        return True

    def _run_image(self) -> None:
        img = Image.open(self.path)
        img.load()
        self.total = 1
        self.set_state("running", "Analysing image")
        ok = self._describe(0, 0.0, img)
        if not self._stop.is_set():
            self.set_state("completed" if ok else "stopped", "Done" if ok else "Stopped")

    def _run_video(self) -> None:
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():
                raise RuntimeError("The video could not be opened. Re-export it as H.264 MP4.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            self.duration = round(n_frames / fps, 2) if n_frames > 0 else 0.0
            stamps = [0.0]
            limit = self.duration if self.duration else self.interval * self.cfg.max_frames
            while len(stamps) < self.cfg.max_frames and stamps[-1] + self.interval < limit - 0.1:
                stamps.append(round(stamps[-1] + self.interval, 3))
            self.total = len(stamps)
            self.set_state("running", f"Analysing {self.total} frames, one every {self.interval:g} s")
            misses = 0
            for i, ts in enumerate(stamps):
                if not self._gate():
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    misses += 1
                    self.total -= 1
                    self.emit("error", message=f"Could not read the frame at {ts:g} s; skipped.", fatal=False)
                    if misses >= 3:
                        raise RuntimeError("The video frames could not be decoded (try an H.264 MP4).")
                    continue
                img = Image.fromarray(frame[:, :, ::-1])
                if not self._describe(i, ts, img):
                    break
            if self._stop.is_set():
                pass  # stop() already reported the state
            else:
                self.set_state("completed", f"Finished {self.processed} frames")
        finally:
            cap.release()


class JobManager:
    def __init__(self, svc: FastVLMService, cfg: Settings):
        self.svc, self.cfg = svc, cfg
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self.upload_dir = cfg.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        for old in self.upload_dir.glob("*"):
            try:
                old.unlink()
            except OSError:
                pass

    def create(self, **kw) -> Job:
        for j in self.jobs.values():           # one active analysis at a time
            j.stop()
        job = Job(self.svc, self.cfg, **kw)
        self.jobs[job.id] = job
        while len(self.jobs) > 12:
            _, old = self.jobs.popitem(last=False)
            old.stop()
        job.start()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def active(self) -> Optional[Job]:
        for j in reversed(self.jobs.values()):
            if not j.finished:
                return j
        return None
