"""VisionAssist API + static dashboard (FastAPI)."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .config import ROOT, settings
from .jobs import JobManager
from .model_service import FastVLMService, ModelNotReady
from .tts import MAX_CHARS as TTS_MAX_CHARS, TTSNoVoice, TTSService, TTSUnavailable
from .assist.config import load_live_settings
from .assist.engine import AssistEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("visionassist")

Image.MAX_IMAGE_PIXELS = 120_000_000
APP_DIR = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
VIDEO_EXT = {".mp4"}

service = FastVLMService(settings)
jobs = JobManager(service, settings)
tts = TTSService()
live_settings = load_live_settings()
engine = AssistEngine(service, tts, live_settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start_loading()          # model is loaded ONCE, in the background
    threading.Thread(target=tts.warm_up, daemon=True, name="tts-warmup").start()
    if live_settings.preload:        # every live model is also loaded once and reused
        engine.hub.preload(["detector", "sed", "asr", "ocr"])
    log.info("hardware: %s", live_settings.hardware)
    yield
    if engine.running:
        engine.stop(announce=False)
    tts.close()


app = FastAPI(title="VisionAssist", version="1.0.0", lifespan=lifespan)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError):
    return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)


# ---------------------------------------------------------------------- helpers
def _sniff(head: bytes, ext: str) -> bool:
    if ext in (".jpg", ".jpeg"):
        return head[:3] == b"\xff\xd8\xff"
    if ext == ".png":
        return head[:8] == b"\x89PNG\r\n\x1a\n"
    if ext == ".mp4":
        return head[4:8] == b"ftyp"
    return False


async def _save_upload(file: UploadFile) -> tuple[Path, str, str]:
    """Validate type + size and stream the upload to disk. Returns (path, kind, filename)."""
    name = file.filename or "upload"
    ext = Path(name).suffix.lower()
    if ext not in IMAGE_EXT | VIDEO_EXT:
        raise ApiError(400, "unsupported_type", f"“{name}” is not supported. Please use JPG, JPEG, PNG or MP4.")
    kind = "image" if ext in IMAGE_EXT else "video"
    limit = (settings.max_image_mb if kind == "image" else settings.max_video_mb) * 1024 * 1024
    dest = jobs.upload_dir / f"{uuid.uuid4().hex}{ext}"
    size = 0
    first = b""
    try:
        with open(dest, "wb") as fh:
            while chunk := await file.read(1024 * 1024):
                if not first:
                    first = chunk[:16]
                size += len(chunk)
                if size > limit:
                    raise ApiError(413, "too_large", f"The file is larger than the {limit // 1024 // 1024} MB limit for {kind}s.")
                fh.write(chunk)
        if size == 0:
            raise ApiError(400, "empty_file", "The file is empty.")
        if not _sniff(first, ext):
            raise ApiError(400, "bad_content", f"“{name}” does not look like a real {ext[1:].upper()} file.")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest, kind, name


def _validate_media(path: Path, kind: str, interval: float) -> None:
    try:
        if kind == "image":
            with Image.open(path) as im:
                im.verify()
            return
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("opencv could not open the file")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            ok, _ = cap.read()
            if not ok:
                raise ValueError("no decodable frames (is it H.264?)")
        finally:
            cap.release()
        duration = frames / fps if frames > 0 else 0
        if duration > settings.max_video_seconds:
            raise ApiError(422, "too_long", f"The video is {duration:.0f} s long; the limit is {settings.max_video_seconds} s.")
        if duration and duration / interval + 1 > settings.max_frames:
            raise ApiError(422, "too_many_frames",
                           f"That would be {int(duration / interval) + 1} frames (limit {settings.max_frames}). Choose a longer interval.")
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ApiError(422, "unreadable", f"This file could not be read as a {kind}: {exc}") from exc


def _need_model() -> None:
    if service.state == "error":
        raise ApiError(503, "model_error", f"The FastVLM model failed to load: {service.error}")
    if not service.ready:
        raise ApiError(503, "model_loading", "The FastVLM model is still loading. Please wait a moment.")


# ---------------------------------------------------------------------- API
@app.get("/api/status")
def status():
    active = jobs.active()
    return {
        "model": {
            "state": service.state, "stage": service.stage, "error": service.error, "hint": service.hint,
            "load_seconds": service.load_seconds, "info": service.info, "busy": service.busy,
            "queue": service.queue_size, "completed": service.completed,
        },
        "active_job": active.id if active else None,
        "limits": {
            "image_mb": settings.max_image_mb, "video_mb": settings.max_video_mb,
            "video_seconds": settings.max_video_seconds, "min_interval": settings.min_interval,
            "max_interval": settings.max_interval,
        },
        "defaults": {"prompt": settings.prompt, "max_new_tokens": settings.max_new_tokens},
        "local_only": True,
        "tts": {"available": tts.available, "engine": tts.engine, "error": tts.last_error},
    }


@app.get("/api/samples")
def samples():
    return [
        {"id": "kitchen", "kind": "image", "title": "Kitchen interior", "url": "/samples/sample-kitchen.jpg",
         "filename": "sample-kitchen.jpg"},
        {"id": "street", "kind": "video", "title": "Pedestrian street (16 s)", "url": "/samples/sample-street.mp4",
         "filename": "sample-street.mp4"},
    ]


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), interval: float = Form(2.0)):
    _need_model()
    if not (settings.min_interval <= interval <= settings.max_interval):
        raise ApiError(422, "bad_interval", f"Interval must be between {settings.min_interval:g} and {settings.max_interval:g} seconds.")
    path, kind, name = await _save_upload(file)
    try:
        await asyncio.to_thread(_validate_media, path, kind, interval)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    job = jobs.create(kind=kind, path=path, filename=name, interval=interval, prompt=settings.prompt,
                      max_new_tokens=settings.max_new_tokens)
    return job.snapshot()


def _job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise ApiError(404, "no_such_job", "That analysis no longer exists.")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _job(job_id).snapshot()


@app.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str):
    j = _job(job_id)
    j.pause()
    return j.snapshot()


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str):
    j = _job(job_id)
    j.resume()
    return j.snapshot()


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    j = _job(job_id)
    j.stop()
    return j.snapshot()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    j = jobs.jobs.pop(job_id, None)
    if j:
        j.stop()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/thumb/{index}")
def thumb(job_id: str, index: int):
    data = _job(job_id).thumbs.get(index)
    if not data:
        raise ApiError(404, "no_thumb", "No thumbnail for that frame.")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/jobs/{job_id}/events")
async def events(job_id: str, request: Request):
    job = _job(job_id)
    last = request.headers.get("last-event-id")
    cursor = int(last) + 1 if last and last.isdigit() else 0

    def fmt(name: str, data: dict, eid: int | None = None) -> str:
        head = f"id: {eid}\n" if eid is not None else ""
        return f"{head}event: {name}\ndata: {json.dumps(data)}\n\n"

    async def gen():
        nonlocal cursor
        pv = 0
        yield "retry: 1500\n\n"
        while True:
            evs, partial, pv_new = await asyncio.to_thread(job.wait, cursor, pv, 15.0)
            for e in evs:
                yield fmt(e.name, e.data, e.id)
                cursor = e.id + 1
                if e.name == "done":
                    return
            if partial is not None:
                pv = pv_new
                yield fmt("partial", partial)
            if not evs and partial is None:
                yield ": keepalive\n\n"
            if await request.is_disconnected():
                return

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/describe/image")
async def describe_image(file: UploadFile = File(...)):
    """Synchronous single-image endpoint (same model + prompt as the dashboard)."""
    _need_model()
    path, kind, _ = await _save_upload(file)
    try:
        if kind != "image":
            raise ApiError(400, "not_image", "This endpoint only accepts JPG, JPEG or PNG images.")
        await asyncio.to_thread(_validate_media, path, "image", 1.0)
        img = Image.open(path)
        img.load()
        try:
            task = service.submit(img, settings.prompt, max_new_tokens=settings.max_new_tokens, priority=0)
        except ModelNotReady as exc:
            raise ApiError(503, "model_loading", str(exc)) from exc
        res = await asyncio.wrap_future(task.future)
    finally:
        path.unlink(missing_ok=True)
    return {"text": res.text, "inference_ms": round(res.inference_ms), "encoder_ms": round(res.encoder_ms),
            "ttft_ms": round(res.ttft_ms), "visual_tokens": res.visual_tokens, "new_tokens": res.new_tokens}


@app.get("/api/tts/voices")
async def tts_voices():
    return {"engine": tts.engine, "voices": await asyncio.to_thread(tts.voices) if tts.available else []}


@app.post("/api/tts")
async def tts_speak(request: Request):
    """Synthesise one short piece of text to a WAV file with the local speech engine (Windows SAPI / espeak-ng)."""
    if not tts.available:
        raise ApiError(501, "tts_unavailable", "No local speech engine is installed on this computer; the browser voice is used instead.")
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        raise ApiError(400, "bad_request", "Send JSON like {\"text\": \"Hello\"}.") from None
    text = str(body.get("text", "")).strip() if isinstance(body, dict) else ""
    voice = str(body.get("voice", "") or "") if isinstance(body, dict) else ""
    if not text:
        raise ApiError(400, "empty_text", "There is no text to speak.")
    if len(text) > TTS_MAX_CHARS:
        raise ApiError(413, "text_too_long", f"Text is limited to {TTS_MAX_CHARS} characters per request.")
    try:
        wav = await asyncio.to_thread(tts.synthesize, text, voice)
    except TTSNoVoice as exc:
        raise ApiError(404, "no_voice", str(exc)) from exc
    except TTSUnavailable as exc:
        tts.last_error = str(exc)
        log.warning("TTS failed: %s", exc)
        raise ApiError(500, "tts_failed", f"Speech synthesis failed: {exc}") from exc
    return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------- static dashboard
NO_CACHE = {"Cache-Control": "no-store"}


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html", headers=NO_CACHE)


@app.get("/files")
def files_page():
    """The original upload-based image/video describer."""
    return FileResponse(APP_DIR / "static" / "files.html", headers=NO_CACHE)


# ---------------------------------------------------------------------- live dual-mode assistant
async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


@app.get("/api/live/status")
def live_status():
    st = engine.status()
    st["hardware"] = live_settings.hardware
    st["fastvlm"] = {"state": service.state, "stage": service.stage, "error": service.error, "hint": service.hint,
                     "info": service.info, "busy": service.busy}
    return st


@app.post("/api/live/start")
async def live_start(request: Request):
    b = await _body(request)
    try:
        return await asyncio.to_thread(engine.start, str(b.get("mode", "")), b.get("language"))
    except ValueError as exc:
        raise ApiError(400, "bad_mode", str(exc)) from exc


@app.post("/api/live/stop")
async def live_stop():
    return await asyncio.to_thread(engine.stop)


@app.post("/api/live/settings")
async def live_settings_update(request: Request):
    return engine.update(**(await _body(request)))


@app.post("/api/live/ask")
async def live_ask(request: Request):
    b = await _body(request)
    q = str(b.get("question", "")).strip()
    if not q:
        raise ApiError(400, "empty_question", "Type or say a question first.")
    engine.ask(q[:300], source="text")
    return {"ok": True}


@app.post("/api/live/ptt/{action}")
def live_ptt(action: str):
    if action == "start":
        return {"ok": engine.ptt_start()}
    if action == "stop":
        return {"ok": engine.ptt_stop()}
    raise ApiError(404, "bad_action", "Use start or stop.")


@app.post("/api/live/action/{name}")
def live_action(name: str):
    acts = {"describe": engine.describe_now, "read": engine.read_now, "objects": engine.objects_now,
            "repeat": engine.speech.repeat, "silence": engine.speech.stop}
    if name not in acts:
        raise ApiError(404, "bad_action", f"Unknown action {name}.")
    res = acts[name]()
    return {"ok": True, "result": res if isinstance(res, (str, bool)) else None}


@app.get("/api/live/history")
def live_history(n: int = 100):
    return {"events": list(engine.bus.history)[-n:],
            "alerts": [a.as_dict(engine.lang) for a in engine.alerts.recent(n)]}


@app.get("/api/live/metrics")
def live_metrics():
    snap = engine.metrics.snapshot()
    snap["pipelines"] = engine.status()["pipelines"]
    return snap


@app.get("/api/live/devices")
async def live_devices(probe_cameras: bool = False):
    from .assist.audio import list_input_devices
    out = {"microphones": await asyncio.to_thread(list_input_devices), "camera_source": live_settings.camera_source}
    if probe_cameras and not (engine.camera and engine.camera.running):
        from .assist.video import probe_cameras as probe
        try:
            out["cameras"] = await asyncio.to_thread(probe)
        except Exception as exc:  # noqa: BLE001
            out["cameras"] = [{"error": str(exc)}]
    return out


@app.get("/api/live/frame.jpg")
def live_frame():
    data = engine.camera.jpeg() if engine.camera else b""
    if not data:
        raise ApiError(404, "no_frame", "The camera is not running.")
    return Response(data, media_type="image/jpeg", headers=NO_CACHE)


@app.get("/api/live/preview.mjpg")
async def live_preview(request: Request):
    async def gen():
        while engine.camera is not None:
            if await request.is_disconnected():
                return
            data = await asyncio.to_thread(engine.camera.jpeg) if engine.camera else b""
            if data:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
            await asyncio.sleep(0.125)
    if engine.camera is None:
        raise ApiError(404, "no_camera", "The camera is not running.")
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame", headers=NO_CACHE)


@app.websocket("/ws/live")
async def live_ws(ws: WebSocket):
    await ws.accept()
    q = engine.bus.subscribe()
    try:
        st = engine.status()
        await ws.send_json({"type": "status", **st})
        for ev in list(engine.bus.history)[-60:]:
            await ws.send_json({**ev, "replay": True})
        while True:
            ev = await q.get()
            await ws.send_json(ev)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        engine.bus.unsubscribe(q)


@app.get("/samples/CREDITS.md")
def credits():
    return FileResponse(APP_DIR / "samples" / "CREDITS.md", media_type="text/plain; charset=utf-8")


app.mount("/samples", StaticFiles(directory=APP_DIR / "samples"), name="samples")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
