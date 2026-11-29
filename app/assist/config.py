"""Live-assistant settings (.env), with hardware-aware defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

from ..config import ROOT, _path  # noqa: F401  (loads .env)
from .hardware import detect


def _get(name: str, default):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    raw = raw.strip()
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        try:
            return int(raw)
        except ValueError:
            return default
    if isinstance(default, float):
        try:
            return float(raw)
        except ValueError:
            return default
    return raw


@dataclass
class LiveSettings:
    models_dir: Path
    language: str = "en"
    # ---- video
    camera_source: str = "0"            # camera index or a video file path (looped; for demos/tests)
    camera_width: int = 640
    camera_height: int = 480
    detect_interval: float = 1.0        # s between YOLO passes on the newest frame
    scene_min_interval: float = 10.0    # s: never describe more often than this
    scene_max_interval: float = 60.0    # s: re-describe at least this often while the scene changes slowly
    change_threshold: float = 0.10      # 0..1 visual change score that counts as "scene changed"
    auto_describe: bool = True
    auto_ocr: bool = True
    ocr_interval: float = 12.0
    yolo_model: str = "yolo11n.pt"            # COCO
    yolo_extra_model: str = "yolov8n-oiv7.pt" # Open Images: doors, windows, stairs, signs (empty = off)
    yolo_conf: float = 0.3
    yolo_extra_conf: float = 0.2
    yolo_imgsz: int = 512
    live_max_new_tokens: int = 60
    vqa_max_new_tokens: int = 50
    scene_image_size: int = 512         # FastVLM input px for auto scene descriptions (64 visual tokens); 0 = native 1024
    vqa_image_size: int = 768           # FastVLM input px for questions (144 tokens); 0 = native 1024 (256 tokens)
    vlm_fallback: str = "template"      # template | none
    # ---- audio
    audio_source: str = ""              # empty = default microphone; or a WAV path (simulation)
    mic_device: str = ""                # sounddevice index or name substring
    sample_rate: int = 16000
    ring_seconds: float = 120.0
    asr_model: str = "base"
    asr_hindi_model: str = "small"      # used for Hindi segments when downloaded (empty = same model for both)
    asr_compute: str = "int8"
    asr_threads: int = 2
    asr_beam: int = 1
    asr_language: str = "auto"          # auto (en/hi) | en | hi
    vad_threshold_db: float = 10.0      # dB above adaptive noise floor that counts as voice
    sed_checkpoint: str = "Cnn14_16k_mAP=0.438.pth"
    sed_window: float = 1.0
    sed_hop: float = 0.5
    sed_threshold_scale: float = 1.0    # multiply every per-event threshold
    # ---- output
    tts_engine: str = "auto"            # auto | piper | sapi | browser | none
    piper_voice_en: str = "en_US-lessac-medium"
    piper_voice_hi: str = "hi_IN-pratham-medium"
    volume: float = 1.0
    speech_rate: float = 1.0
    translate_en_hi: str = "Helsinki-NLP/opus-mt-en-hi"
    translate_hi_en: str = "Helsinki-NLP/opus-mt-hi-en"
    preload: bool = True
    hardware: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["models_dir"] = str(self.models_dir)
        return d


def load_live_settings() -> LiveSettings:
    hw = detect(check_torch=False)
    low = hw.tier == "low"
    s = LiveSettings(models_dir=_path(_get("MODELS_DIR", "models")))
    defaults_by_tier = {
        "detect_interval": 1.0 if low else 0.5,
        "scene_min_interval": 12.0 if low else 6.0,
        "yolo_imgsz": 480 if low else 640,
        "scene_image_size": 512 if low else 768,
        "vqa_image_size": 768 if low else 0,
        "asr_model": "base" if low else "small",
        "asr_hindi_model": "small" if low else "",
        "asr_threads": 2 if low else 4,
        "asr_beam": 1 if low else 3,
    }
    for k, v in defaults_by_tier.items():
        setattr(s, k, v)
    for f in list(s.__dataclass_fields__):
        if f in ("models_dir", "hardware"):
            continue
        env = "DEFAULT_LANGUAGE" if f == "language" else f.upper()
        setattr(s, f, _get(env, getattr(s, f)))
    if s.language not in ("en", "hi"):
        s.language = "en"
    s.hardware = hw.as_dict()
    return s
