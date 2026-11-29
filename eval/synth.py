"""Synthetic but controlled test material: signs for OCR, alarm-like sounds for SED, TTS speech for ASR.
Synthetic sounds are a sanity check of the pipeline, not a substitute for a real recorded benchmark."""
from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np

SR = 16000


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def siren(sec=3.0):          # "yelp" siren: 700-1600 Hz sweep at 4 Hz, square-ish timbre
    t = _t(sec)
    f = 1150 + 450 * np.sin(2 * np.pi * 4 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (0.3 * np.tanh(3 * np.sin(ph))).astype(np.float32)


def smoke_alarm(sec=3.0):    # 3.1 kHz beeps, 0.5 s on / 0.5 s off
    t = _t(sec)
    on = (np.floor(t / 0.5) % 2 == 0)
    return (0.5 * np.sin(2 * np.pi * 3100 * t) * on).astype(np.float32)


def car_horn(sec=1.5):       # two-tone square-ish horn ~ 420 + 500 Hz
    t = _t(sec)
    x = np.sign(np.sin(2 * np.pi * 420 * t)) + np.sign(np.sin(2 * np.pi * 500 * t))
    return (0.25 * x).astype(np.float32)


def doorbell(sec=2.0):       # ding-dong: 660 Hz then 523 Hz, decaying
    t = _t(sec / 2)
    env = np.exp(-3 * t)
    ding = np.sin(2 * np.pi * 660 * t) * env + 0.3 * np.sin(2 * np.pi * 1320 * t) * env
    dong = np.sin(2 * np.pi * 523 * t) * env + 0.3 * np.sin(2 * np.pi * 1046 * t) * env
    return (0.5 * np.concatenate([ding, dong])).astype(np.float32)


def noise(sec=3.0, level=0.01, seed=0):
    return (np.random.default_rng(seed).normal(0, level, int(sec * SR))).astype(np.float32)


# Only sounds that a simple synthesiser reproduces convincingly; horns, doorbells, dogs etc. are evaluated on real
# recordings (ESC-50, section "sed_real").
SOUNDS = {"siren": siren, "fire_alarm": smoke_alarm}


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _font(size: int, devanagari: bool):
    from PIL import ImageFont
    cands = (["C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/mangal.ttf",
              "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"] if devanagari else
             ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
    for c in cands:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    # Linux/macOS: ask fontconfig for an installed font that really covers the script
    import shutil
    import subprocess
    if shutil.which("fc-list"):
        pattern = ":lang=hi" if devanagari else ":lang=en:style=Bold"
        try:
            out = subprocess.run(["fc-list", pattern, "file"], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        files = sorted({line.split(":")[0].strip() for line in out.splitlines() if line.strip()})
        files = [f for f in files if f.lower().endswith((".ttf", ".otf")) and os.path.exists(f)]
        if files:
            return ImageFont.truetype(files[0], size)
    return None


def sign(text: str, devanagari: bool = False, size=(640, 480)):
    """A sign on a cluttered background. Returns BGR numpy image or None if no suitable font."""
    from PIL import Image, ImageDraw
    font = _font(64, devanagari)
    if font is None:
        return None
    rng = np.random.default_rng(len(text))
    bg = (rng.integers(60, 200, (size[1] // 20, size[0] // 20, 3))).astype(np.uint8)
    img = Image.fromarray(bg).resize(size, Image.NEAREST)
    d = ImageDraw.Draw(img)
    box = d.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    x0, y0 = (size[0] - w) // 2, (size[1] - h) // 2
    d.rectangle([x0 - 30, y0 - 30, x0 + w + 30, y0 + h + 40], fill=(20, 110, 40))
    d.text((x0, y0), text, font=font, fill=(255, 255, 255))
    return np.array(img)[:, :, ::-1].copy()
