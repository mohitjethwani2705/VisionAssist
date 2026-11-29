"""AssistEngine: wires the independent video and audio pipelines, alerts and speech together.

Threads while running (none waits on another pipeline):
  camera-capture  -> LatestFrame slot (video only, newest frame wins)
  vision          -> FrameSampler -> YOLO -> hazards / scene trigger / OCR trigger
  scene-worker    -> FastVLM (its own worker thread in model_service) or template fallback
  ocr-worker      -> EasyOCR
  vqa             -> one thread per question (FastVLM priority 0, preempts scene descriptions)
  audio (PortAudio callback) -> audio-writer -> AudioRingBuffer (every sample kept)
  sound-events    -> PANNs on overlapping windows (own cursor)
  asr-segmenter / asr-transcriber -> faster-whisper (own cursor)
  speech          -> prioritised TTS
  metrics         -> periodic snapshot to the UI
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable

from . import detector as detmod
from .alerts import Alert, AlertManager
from .asr import SpeechPipeline, WhisperASR
from .audio import FileAudioSource, MicrophoneSource
from .config import LiveSettings
from .events import EventBus
from .hub import ModelHub
from .i18n import CAPTION, HAZARD, IMPORTANT, PHRASES, SCENE, t
from .metrics import Metrics
from .ocr import EasyOCRReader, script_language
from .ringbuffer import AudioRingBuffer
from .sound_events import PANNsTagger, SoundEventPipeline
from .speech import PiperEngine, SapiEngine, SoundDevicePlayer, SpeechManager
from .translate import Translator
from .video import CameraSource, FrameSampler, small_gray
from .vlm import VisionLanguage, similar

log = logging.getLogger("visionassist.engine")

VOICE_COMMANDS = [
    (re.compile(r"^(please )?(describe|what('s| is) (around|in front)|what do you see|आसपास|वर्णन|क्या दिख)", re.I), "describe"),
    (re.compile(r"^(please )?(read|what does it say|पढ़ो|पढ़िए|पढ़ें)", re.I), "read"),
    (re.compile(r"^(please )?(repeat|say (it|that) again|दोहराओ|फिर से)", re.I), "repeat"),
    (re.compile(r"^(stop|quiet|be quiet|चुप|रुको)\W*$", re.I), "stop"),
]


class AssistEngine:
    def __init__(self, service, tts_service, settings: LiveSettings, bus: EventBus | None = None,
                 metrics: Metrics | None = None, hub: ModelHub | None = None,
                 camera_factory: Callable[[], object] | None = None,
                 audio_factory: Callable[[AudioRingBuffer], object] | None = None,
                 speech: SpeechManager | None = None):
        self.cfg = settings
        self.bus = bus or EventBus()
        self.metrics = metrics or Metrics()
        self.lang = settings.language
        self.mode: str | None = None
        self.running = False
        self.vlm = VisionLanguage(service, fallback_enabled=settings.vlm_fallback != "none",
                                  scene_image_size=settings.scene_image_size, vqa_image_size=settings.vqa_image_size)
        self.translator = Translator(settings.models_dir, settings.translate_en_hi, settings.translate_hi_en)
        self.hub = hub or self._default_hub(settings)
        self.alerts = AlertManager()
        self.alerts.listeners.append(self._on_alert)
        self.speech = speech or self._default_speech(settings, tts_service)
        self.speech.volume, self.speech.rate = settings.volume, settings.speech_rate
        self.camera_factory = camera_factory or (lambda: CameraSource(settings.camera_source, settings.camera_width,
                                                                      settings.camera_height, self.metrics))
        self.audio_factory = audio_factory or self._default_audio
        self.ring: AudioRingBuffer | None = None
        self.camera = None
        self.audio = None
        self.sed: SoundEventPipeline | None = None
        self.asr: SpeechPipeline | None = None
        self.sampler: FrameSampler | None = None
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._scene_q: "queue.Queue" = queue.Queue(maxsize=1)
        self._ocr_q: "queue.Queue" = queue.Queue(maxsize=1)
        self.last_dets: list = []
        self.last_dets_ts = 0.0
        self.last_ocr: dict = {}
        self.last_ocr_ts = 0.0
        self.last_scene_en = ""
        self.last_vqa: dict = {}
        self.scene_inflight = False
        self.errors: dict[str, str] = {}
        self._ptt_start: int | None = None
        self.opts = {"auto_describe": settings.auto_describe, "auto_ocr": settings.auto_ocr,
                     "speak_in_deaf_mode": False, "vibration": True, "captions": True}

    # ------------------------------------------------------------------ construction helpers
    def _default_hub(self, s: LiveSettings) -> ModelHub:
        hub = ModelHub()
        hub.add("detector", lambda: detmod.YoloDetector(s.yolo_model, s.models_dir, s.yolo_conf, s.yolo_imgsz,
                                                         extra_weights=s.yolo_extra_model, extra_conf=s.yolo_extra_conf),
                f"Ultralytics YOLO ({s.yolo_model})")
        hub.add("ocr", lambda: EasyOCRReader(s.models_dir), "EasyOCR (Hindi + English)")
        hub.add("asr", lambda: WhisperASR(s.asr_model, s.models_dir, "cpu", s.asr_compute, s.asr_threads, s.asr_beam,
                                       s.asr_hindi_model),
                f"faster-whisper {s.asr_model} ({s.asr_compute})" + (f", Hindi: {s.asr_hindi_model}" if s.asr_hindi_model else ""))
        hub.add("sed", lambda: PANNsTagger(s.models_dir / "panns" / s.sed_checkpoint,
                                           s.models_dir / "panns" / "class_labels_indices.csv"),
                "PANNs CNN14 16 kHz (AudioSet 527 classes)")
        return hub

    def _default_speech(self, s: LiveSettings, tts_service) -> SpeechManager:
        engines = []
        want = s.tts_engine
        if want in ("auto", "piper"):
            try:
                engines.append(PiperEngine(s.models_dir / "piper", {"en": s.piper_voice_en, "hi": s.piper_voice_hi}))
            except Exception as exc:  # noqa: BLE001
                self.errors["piper"] = f"Piper unavailable: {exc}"
        if want in ("auto", "sapi") and tts_service is not None and getattr(tts_service, "engine", None):
            engines.append(SapiEngine(tts_service))
        player = None
        if want not in ("browser", "none"):
            try:
                player = SoundDevicePlayer()
            except Exception as exc:  # noqa: BLE001
                self.errors["player"] = f"audio output unavailable: {exc}"
        sm = SpeechManager(engines, player, publish=self.bus.publish)
        if want == "none":
            sm.enabled = False
        return sm

    def _default_audio(self, ring: AudioRingBuffer):
        src = self.cfg.audio_source.strip()
        if src:
            return FileAudioSource(ring, src, loop=True, metrics=self.metrics)
        return MicrophoneSource(ring, self.cfg.mic_device, metrics=self.metrics)

    # ------------------------------------------------------------------ lifecycle
    def start(self, mode: str, lang: str | None = None) -> dict:
        if mode not in ("vi", "deaf"):
            raise ValueError("mode must be 'vi' or 'deaf'")
        if self.running:
            self.stop(announce=False)
        if lang in ("en", "hi"):
            self.lang = lang
        self.mode, self.running = mode, True
        self.session = getattr(self, "session", 0) + 1     # results from an earlier session are dropped
        self._stop.clear()
        self.errors = {k: v for k, v in self.errors.items() if k in ("piper", "player")}
        self.alerts.reset()
        self.last_scene_en = ""
        self.speech.enabled = mode == "vi" or self.opts["speak_in_deaf_mode"]

        # ---------------- audio pipeline (both modes) ----------------
        self.ring = AudioRingBuffer(self.cfg.sample_rate, self.cfg.ring_seconds)
        try:
            self.audio = self.audio_factory(self.ring)
            self.audio.start()
        except Exception as exc:  # noqa: BLE001
            self.audio = None
            self.errors["microphone"] = (f"Microphone could not be started: {exc}. Check that a microphone is connected "
                                         "and allowed in Windows Settings > Privacy & security > Microphone.")
            log.error(self.errors["microphone"])
        if self.audio is not None:
            self.sed = SoundEventPipeline(self.ring, self.hub["sed"].get, self._on_sound_event, self.metrics,
                                          self.cfg.sed_window, self.cfg.sed_hop, self.cfg.sed_threshold_scale,
                                          on_frame=self._on_sound_frame)
            self.sed.start()
            self.asr = SpeechPipeline(self.ring, self.hub["asr"].get, self._on_caption, self.metrics,
                                      self.cfg.vad_threshold_db, self.cfg.asr_language)
            self.asr.continuous = mode == "deaf" and self.opts["captions"]
            self.asr.start()

        # ---------------- video pipeline (visually impaired mode) ----------------
        if mode == "vi":
            self.sampler = FrameSampler(self.cfg.detect_interval, self.cfg.scene_min_interval,
                                        self.cfg.scene_max_interval, self.cfg.change_threshold, self.cfg.ocr_interval)
            try:
                self.camera = self.camera_factory()
                self.camera.start()
            except Exception as exc:  # noqa: BLE001
                self.camera = None
                self.errors["camera"] = str(exc)
                log.error("camera: %s", exc)
            if self.camera is not None:
                self._spawn(self._vision_loop, "vision")
                self._spawn(self._scene_worker, "scene-worker")
                self._spawn(self._ocr_worker, "ocr-worker")
            if self.lang == "hi":
                threading.Thread(target=lambda: self.translator.safe("Ready.", "en", "hi"), daemon=True).start()
        self._spawn(self._metrics_loop, "metrics")
        self.bus.publish("status", **self.status())
        self.speech.say(t("started_vi" if mode == "vi" else "started_deaf", self.lang), self.lang, IMPORTANT, "info")
        for k, v in self.errors.items():
            self.bus.publish("error", component=k, message=v)
        return self.status()

    def _spawn(self, fn, name: str) -> None:
        th = threading.Thread(target=self._guard(fn, name), name=name, daemon=True)
        self._threads.append(th)
        th.start()

    def _guard(self, fn, name: str):
        def run():
            while not self._stop.is_set():
                try:
                    fn()
                    return
                except Exception as exc:  # noqa: BLE001  graceful recovery: log, report, restart the loop
                    log.exception("%s crashed; restarting", name)
                    self.errors[name] = f"{type(exc).__name__}: {exc}"
                    self.bus.publish("error", component=name, message=self.errors[name])
                    time.sleep(1.0)
        return run

    def stop(self, announce: bool = True) -> dict:
        self._stop.set()
        self.running = False
        try:
            self.vlm.preempt_scene()                       # don't finish (or speak) a scene for a stopped session
        except Exception:  # noqa: BLE001
            pass
        for comp in (self.sed, self.asr):
            if comp:
                comp.stop()
        if self.audio:
            self.audio.stop()
        if self.camera:
            self.camera.stop()
        if self.ring:
            self.ring.close()
        for q in (self._scene_q, self._ocr_q):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for th in self._threads:
            th.join(timeout=2)
        self._threads = []
        self.camera = self.audio = self.sed = self.asr = None
        self.speech.stop()
        if announce and self.mode == "vi":
            self.speech.say(t("stopped", self.lang), self.lang, IMPORTANT, "info")
        self.mode = None
        self.bus.publish("status", **self.status())
        return self.status()

    # ------------------------------------------------------------------ video pipeline
    def _vision_loop(self) -> None:
        last_id = -1
        while not self._stop.is_set():
            cam = self.camera
            if cam is None:
                return
            fid, frame, ts = cam.slot.get(after=last_id, timeout=1.0)
            if frame is None or fid == last_id:
                continue
            last_id = fid
            now = time.monotonic()
            if not self.sampler.should_detect(now):
                wait = self.sampler.detect_interval - (now - self.sampler.last_detect)
                self._stop.wait(max(0.0, min(wait, 0.5)))
                continue
            dets = self._detect(frame)
            gray = small_gray(frame)
            self.metrics.gauge("frames_seen", self.sampler.frames_seen)
            self.metrics.gauge("frames_analysed", self.sampler.frames_analysed)
            self.metrics.gauge("camera_frames_dropped_by_design", cam.slot.dropped)
            if self.mode == "vi":
                self._check_visual_hazards(dets)
            if self.opts["auto_describe"] and not self.scene_inflight and self.vlm.mode in ("fastvlm", "fallback"):
                ok, reason, score = self.sampler.scene_decision(now, gray, detmod.signature(dets) if dets is not None else None)
                self.metrics.gauge("scene_change_score", round(score, 3))
                if ok:
                    self.sampler.mark_scene(now, gray, detmod.signature(dets) if dets is not None else None)
                    self._offer(self._scene_q, (frame, dets or [], reason, ts))
            if self.opts["auto_ocr"] and self.sampler.ocr_decision(now, gray):
                self.sampler.mark_ocr(now, gray)
                self._offer(self._ocr_q, (frame, False))

    @staticmethod
    def _offer(q: "queue.Queue", item) -> None:
        """Bounded queue of size 1 with drop-oldest overflow: the newest request wins."""
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def _detect(self, frame):
        det = self.hub["detector"].try_get()
        if det is None:
            self.errors["detector"] = self.hub["detector"].error or "detector unavailable"
            return None
        dets, ms = det.detect(frame)
        self.metrics.latency("yolo_ms", ms)
        self.metrics.tick("vision_fps")
        self.last_dets, self.last_dets_ts = dets, time.monotonic()
        self.bus.publish("detections", objects=[d.as_dict() for d in dets], summary=detmod.describe(dets, self.lang),
                         summary_en=detmod.describe(dets, "en"), latency_ms=round(ms))
        return dets

    def _check_visual_hazards(self, dets) -> None:
        if not dets:
            return
        hz = detmod.hazards(dets)
        if not hz:
            return
        kind, d = hz[0]
        banner = PHRASES["vehicle_banner" if kind == "vehicle" else "obstacle_banner"]
        text = {"en": detmod.hazard_phrase(kind, d, "en"), "hi": detmod.hazard_phrase(kind, d, "hi")}
        self.alerts.raise_alert(Alert(key=f"vision:{kind}:{d.name}", priority=HAZARD, source="vision", banner=banner,
                                      text=text, spoken=text, icon="🚗" if kind == "vehicle" else "⚠️",
                                      confidence=d.conf), cooldown=10.0)

    def _scene_worker(self) -> None:
        while not self._stop.is_set():
            item = self._scene_q.get()
            if item is None:
                return
            frame, dets, reason, frame_ts = item
            self.scene_inflight = True
            try:
                self._describe(frame, dets, reason, frame_ts, manual=False)
            finally:
                self.scene_inflight = False

    def _describe(self, frame, dets, reason: str, frame_ts: float, manual: bool) -> dict | None:
        ocr_text = self.last_ocr.get("text", "") if time.monotonic() - self.last_ocr_ts < 20 else ""
        session = getattr(self, "session", 0)
        ans = self.vlm.describe(frame, dets, ocr_text, self.cfg.live_max_new_tokens)
        if ans.cancelled or not ans.text or session != getattr(self, "session", 0) or (not manual and not self.running):
            return None
        if ans.source == "fastvlm":
            self.metrics.latency("fastvlm_scene_ms", ans.inference_ms)
            self.metrics.latency("fastvlm_ttft_ms", ans.ttft_ms)
            self.metrics.latency("fastvlm_encoder_ms", ans.encoder_ms)
            self.metrics.gauge("fastvlm_visual_tokens", ans.visual_tokens)
        unchanged = not manual and self.last_scene_en and similar(ans.text, self.last_scene_en) > 0.6
        text = self._to_lang(ans.text)
        if ans.source == "fallback":
            text = t("fallback_prefix", self.lang) + text
        e2e = (time.monotonic() - frame_ts) * 1000
        self.metrics.latency("scene_end_to_end_ms", e2e)
        ev = self.bus.publish("scene", text=text, text_en=ans.text, lang=self.lang, source=ans.source, reason=reason,
                              unchanged=bool(unchanged), inference_ms=round(ans.inference_ms), ttft_ms=round(ans.ttft_ms),
                              visual_tokens=ans.visual_tokens, end_to_end_ms=round(e2e))
        if not unchanged:
            self.last_scene_en = ans.text
            if self.mode == "vi":
                self.speech.say(text, self.lang, IMPORTANT if manual else SCENE, "scene" if not manual else "response",
                                max_age=20)
        return ev

    def _ocr_worker(self) -> None:
        while not self._stop.is_set():
            item = self._ocr_q.get()
            if item is None:
                return
            frame, manual = item
            self._read(frame, manual)

    def _read(self, frame, manual: bool) -> dict:
        reader = self.hub["ocr"].try_get()
        if reader is None:
            msg = self.hub["ocr"].error or "OCR unavailable"
            self.errors["ocr"] = msg
            return {"text": "", "error": msg}
        res = reader.read(frame)
        self.metrics.latency("ocr_ms", res["latency_ms"])
        text = res["text"]
        prev = self.last_ocr.get("text", "")
        self.last_ocr, self.last_ocr_ts = res, time.monotonic()
        translated = ""
        if text and res["language"] in ("en", "hi") and res["language"] != self.lang:
            translated, ok = self.translator.safe(text, res["language"], self.lang)
            if not ok:
                translated = ""
        self.bus.publish("ocr", text=text, language=res["language"], translated=translated, lang=self.lang,
                         lines=res["lines"], latency_ms=round(res["latency_ms"]), manual=manual)
        if self.mode == "vi":
            if text and (manual or similar(text, prev) < 0.7):
                spoken = translated or text
                say_lang = self.lang if (translated or res["language"] == self.lang) else res["language"]
                self.speech.say(t("sign_says", say_lang, text=spoken), say_lang, IMPORTANT if manual else SCENE,
                                "ocr", max_age=20)
            elif manual and not text:
                self.speech.say(t("no_text", self.lang), self.lang, IMPORTANT, "response")
        return res

    def _to_lang(self, text_en: str) -> str:
        if self.lang == "en":
            return text_en
        out, ok = self.translator.safe(text_en, "en", self.lang)
        return out

    # ------------------------------------------------------------------ user actions (VI)
    def _latest_frame(self):
        if not self.camera:
            return None, 0.0
        _, frame, ts = self.camera.slot.peek()
        return frame, ts

    def describe_now(self) -> None:
        frame, ts = self._latest_frame()
        if frame is None:
            self.speech.say(t("no_camera", self.lang), self.lang, IMPORTANT, "response")
            return

        def run():
            dets = self._detect(frame) or []
            if self.vlm.mode == "loading":
                summary = detmod.describe(dets, self.lang) or t("nothing_detected", self.lang)
                self.bus.publish("scene", text=summary, text_en=detmod.describe(dets, "en"), lang=self.lang,
                                 source="detector", reason="manual-model-loading", unchanged=False)
                self.speech.say(summary, self.lang, IMPORTANT, "response")
                return
            self._describe(frame, dets, "manual", ts, manual=True)
        threading.Thread(target=self._guard_once(run, "describe"), daemon=True).start()

    def objects_now(self) -> str:
        dets = self.last_dets or []
        summary = detmod.describe(dets, self.lang) or t("nothing_detected", self.lang)
        self.speech.say(summary, self.lang, IMPORTANT, "response")
        return summary

    def read_now(self) -> None:
        frame, _ = self._latest_frame()
        if frame is None:
            self.speech.say(t("no_camera", self.lang), self.lang, IMPORTANT, "response")
            return
        threading.Thread(target=self._guard_once(lambda: self._read(frame, True), "read"), daemon=True).start()

    def _guard_once(self, fn, name):
        def run():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                log.exception("%s failed", name)
                self.bus.publish("error", component=name, message=f"{type(exc).__name__}: {exc}")
        return run

    def ask(self, question: str, source: str = "text", asked_at: float | None = None) -> None:
        question = (question or "").strip()
        asked_at = asked_at or time.monotonic()
        if not question:
            self.speech.say(t("didnt_hear", self.lang), self.lang, IMPORTANT, "response")
            return
        for rx, cmd in VOICE_COMMANDS:
            if source == "voice" and rx.search(question):
                self.bus.publish("command", command=cmd, heard=question)
                {"describe": self.describe_now, "read": self.read_now, "repeat": self.speech.repeat,
                 "stop": self.speech.stop}[cmd]()
                return
        threading.Thread(target=self._guard_once(lambda: self._answer(question, source, asked_at), "vqa"),
                         daemon=True).start()

    def _answer(self, question: str, source: str, asked_at: float) -> None:
        frame, _ = self._latest_frame()
        self.bus.publish("question", text=question, source=source)
        if frame is None:
            self.speech.say(t("no_camera", self.lang), self.lang, IMPORTANT, "response")
            return
        q_lang = script_language(question)
        q_en = question
        if q_lang == "hi":
            q_en, _ = self.translator.safe(question, "hi", "en")
        dets = self._detect(frame) or []                     # fresh evidence for exactly this frame
        ocr_text = self.last_ocr.get("text", "") if time.monotonic() - self.last_ocr_ts < 15 else ""
        if re.search(r"\b(written|write|say|says|read|text|sign|board|label|name)\b|लिखा|पढ़", question, re.I):
            ocr_text = self._read(frame, manual=False).get("text", "") or ocr_text
        ans = self.vlm.answer(frame, q_en, dets, ocr_text, self.cfg.vqa_max_new_tokens)
        text_en = ans.text or t("uncertain", "en")
        text = self._to_lang(text_en)
        if ans.source == "fallback":
            text = t("fallback_prefix", self.lang) + text
        e2e = (time.monotonic() - asked_at) * 1000
        self.metrics.latency("vqa_end_to_end_ms", e2e)
        if ans.source == "fastvlm":
            self.metrics.latency("fastvlm_vqa_ms", ans.inference_ms)
            self.metrics.latency("fastvlm_ttft_ms", ans.ttft_ms)
        self.last_vqa = {"question": question, "answer": text, "answer_en": text_en}
        self.bus.publish("vqa", question=question, question_en=q_en, answer=text, answer_en=text_en, lang=self.lang,
                         source=ans.source, inference_ms=round(ans.inference_ms), ttft_ms=round(ans.ttft_ms),
                         visual_tokens=ans.visual_tokens, end_to_end_ms=round(e2e),
                         evidence={"objects": detmod.objects_for_prompt(dets), "ocr": ocr_text})
        self.speech.say(text, self.lang, IMPORTANT, "response", max_age=60)

    def ptt_start(self) -> bool:
        if not self.ring or not self.audio:
            return False
        self._ptt_start = max(0, self.ring.written - int(0.25 * self.ring.sr))
        self.speech.stop()                                   # don't talk over the user
        self.bus.publish("listening", on=True)
        return True

    def ptt_stop(self) -> bool:
        if self._ptt_start is None or not self.ring or not self.asr:
            return False
        start, self._ptt_start = self._ptt_start, None
        asked_at = time.monotonic()
        self.bus.publish("listening", on=False)

        def finish():
            time.sleep(0.35)                                  # include the tail of the last word
            end = self.ring.written
            if end - start < int(0.4 * self.ring.sr):
                self.speech.say(t("didnt_hear", self.lang), self.lang, IMPORTANT, "response")
                return

            def on_text(res):
                self.bus.publish("heard", text=res.get("text", ""), language=res.get("language"),
                                 latency_ms=round(res.get("latency_ms", 0)))
                self.ask(res.get("text", ""), source="voice", asked_at=asked_at)
            self.asr.submit_question(start, end, on_text)
        threading.Thread(target=finish, daemon=True).start()
        return True

    # ------------------------------------------------------------------ audio pipeline callbacks
    def _on_sound_frame(self, info: dict) -> None:
        self.bus.publish("sound_frame", **info)

    def _on_sound_event(self, ev, score: float, label: str, info: dict) -> None:
        a = Alert(key=f"sound:{ev.key}", priority=ev.priority, source="audio", banner=ev.banner, text=ev.text,
                  spoken=ev.spoken or ev.text, icon=ev.icon, confidence=round(score, 3),
                  detected_at_audio_s=info.get("window_end_s"), latency_ms=info.get("latency_ms"))
        if self.alerts.raise_alert(a, cooldown=ev.cooldown):
            self.metrics.inc(f"sound_event_{ev.key}")
            self.bus.publish("sound_event", key=ev.key, label=label, confidence=round(score, 3),
                             description=ev.text.get(self.lang), priority=ev.priority, **info)

    def _on_caption(self, res: dict) -> None:
        if res.get("error"):
            self.bus.publish("error", component="asr", message=res["error"])
            return
        if not res.get("text"):
            return
        self.bus.publish("caption", text=res["text"], language=res.get("language"), start_s=res.get("start_s"),
                         end_s=res.get("end_s"), latency_ms=round(res.get("latency_ms", 0)),
                         end_to_end_ms=res.get("end_to_end_ms"), priority=CAPTION)

    def _on_alert(self, alert: Alert) -> None:
        self.bus.publish("alert", **alert.as_dict(self.lang))
        if self.mode == "vi" or self.opts["speak_in_deaf_mode"]:
            self.speech.say(alert.spoken.get(self.lang) or alert.spoken.get("en"), self.lang, alert.priority, "alert",
                            max_age=8)

    # ------------------------------------------------------------------ settings / status
    def update(self, **kw) -> dict:
        if kw.get("language") in ("en", "hi"):
            self.lang = kw["language"]
        if "volume" in kw:
            self.speech.volume = max(0.0, min(2.0, float(kw["volume"])))
        if "rate" in kw:
            self.speech.rate = max(0.5, min(2.0, float(kw["rate"])))
        for k in ("auto_describe", "auto_ocr", "speak_in_deaf_mode", "vibration", "captions"):
            if k in kw:
                self.opts[k] = bool(kw[k])
        if self.asr and "captions" in kw:
            self.asr.continuous = self.mode == "deaf" and self.opts["captions"]
        if "speak_in_deaf_mode" in kw and self.mode == "deaf":
            self.speech.enabled = self.opts["speak_in_deaf_mode"]
        if self.sampler:
            for k, attr in (("detect_interval", "detect_interval"), ("scene_min_interval", "scene_min"),
                            ("scene_max_interval", "scene_max"), ("ocr_interval", "ocr_interval"),
                            ("change_threshold", "change_threshold")):
                if k in kw:
                    setattr(self.sampler, attr, float(kw[k]))
        for k in ("detect_interval", "scene_min_interval", "scene_max_interval", "ocr_interval", "change_threshold"):
            if k in kw:
                setattr(self.cfg, k, float(kw[k]))
        self.bus.publish("status", **self.status())
        return self.status()

    def status(self) -> dict:
        cam = self.camera
        aud = self.audio
        return {
            "running": self.running, "mode": self.mode, "language": self.lang, "options": self.opts,
            "camera": {"running": bool(cam and cam.running), "description": getattr(cam, "description", ""),
                       "error": self.errors.get("camera") or getattr(cam, "error", None),
                       "fps": self.metrics.rates["camera_fps"].value() if "camera_fps" in self.metrics.rates else 0},
            "microphone": {"running": bool(aud and aud.running), "description": getattr(aud, "description", ""),
                           "error": self.errors.get("microphone"),
                           "level_db": round(getattr(aud, "level_db", -120.0), 1) if aud else None,
                           "digital_silence": bool(aud and aud.digital_silence),
                           "driver_overflows": getattr(aud, "driver_overflows", 0) if aud else 0},
            "pipelines": {
                "audio_samples": self.ring.written if self.ring else 0,
                "sed_windows": self.sed.windows_done if self.sed else 0,
                "sed_backlog_windows": self.sed.backlog_windows() if self.sed else 0,
                "sed_error": self.sed.error if self.sed else None,
                "asr_segments": self.asr.segments_found if self.asr else 0,
                "asr_transcribed": self.asr.transcribed if self.asr else 0,
                "asr_backlog_s": self.asr.backlog_seconds() if self.asr else 0,
                "asr_error": self.asr.error if self.asr else None,
                "asr_continuous": bool(self.asr and self.asr.continuous),
                "frames_seen": self.sampler.frames_seen if self.sampler else 0,
                "frames_analysed": self.sampler.frames_analysed if self.sampler else 0,
                "scene_inflight": self.scene_inflight,
            },
            "vlm": {"mode": self.vlm.mode, "state": self.vlm.service.state, "error": self.vlm.service.error,
                    "fallback": self.vlm.fallback.name if self.vlm.fallback else None},
            "models": self.hub.status(),
            "translation": {"en_hi": self.translator.available("en", "hi"), "hi_en": self.translator.available("hi", "en"),
                            "errors": {f"{a}->{b}": e for (a, b), e in self.translator.errors.items()}},
            "speech": self.speech.describe(),
            "errors": self.errors,
            "alerts_suppressed": self.alerts.suppressed,
            "settings": {k: getattr(self.cfg, k) for k in ("detect_interval", "scene_min_interval", "scene_max_interval",
                                                           "ocr_interval", "change_threshold", "asr_model",
                                                           "yolo_model", "sed_window", "sed_hop")},
        }

    def _metrics_loop(self) -> None:
        while not self._stop.wait(2.0):
            if self.asr:
                self.metrics.gauge("asr_backlog_s", self.asr.backlog_seconds())
            snap = self.metrics.snapshot()
            snap["pipelines"] = self.status()["pipelines"]
            self.bus.publish("metrics", **snap)
