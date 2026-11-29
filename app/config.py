"""Runtime configuration. Everything can be overridden from a .env file in the project root."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# The whole app is local-only: never let transformers / huggingface_hub reach for the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _path(value: str) -> Path:
    p = Path(os.path.expanduser(value))
    return p if p.is_absolute() else (ROOT / p).resolve()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


DEFAULT_PROMPT = (
    "Describe this scene for a blind person in 2 or 3 short, simple sentences. Name the main objects "
    "and people, say what the people are doing, and warn about any obstacle in the way."
)


@dataclass(frozen=True)
class Settings:
    repo_path: Path          # clone of github.com/apple/ml-fastvlm
    model_path: Path         # checkpoint folder, e.g. checkpoints/llava-fastvithd_0.5b_stage3
    device: str              # cpu | cuda | mps
    dtype: str               # float32 | bfloat16 | float16
    threads: int             # 0 = torch default
    image_size: int          # 0 = native 1024 px (256 visual tokens); 512 -> 64 tokens, ~4x faster encoder on CPU
    max_new_tokens: int
    repetition_penalty: float
    prompt: str
    host: str
    port: int
    data_dir: Path
    max_image_mb: int
    max_video_mb: int
    max_video_seconds: int
    max_frames: int
    min_interval: float
    max_interval: float


def load_settings() -> Settings:
    return Settings(
        repo_path=_path(os.getenv("FASTVLM_REPO", "ml-fastvlm")),
        model_path=_path(os.getenv("MODEL_PATH", "checkpoints/llava-fastvithd_0.5b_stage3")),
        device=os.getenv("DEVICE", "cpu").strip().lower(),
        dtype=os.getenv("DTYPE", "float32").strip().lower(),
        threads=_int("THREADS", 0),
        image_size=_int("VLM_IMAGE_SIZE", 0),
        max_new_tokens=_int("MAX_NEW_TOKENS", 90),
        repetition_penalty=_float("REPETITION_PENALTY", 1.15),
        prompt=os.getenv("PROMPT", DEFAULT_PROMPT),
        host=os.getenv("HOST", "127.0.0.1"),
        port=_int("PORT", 8000),
        data_dir=_path(os.getenv("DATA_DIR", "data")),
        max_image_mb=_int("MAX_IMAGE_MB", 15),
        max_video_mb=_int("MAX_VIDEO_MB", 200),
        max_video_seconds=_int("MAX_VIDEO_SECONDS", 600),
        max_frames=_int("MAX_FRAMES", 400),
        min_interval=_float("MIN_INTERVAL", 0.5),
        max_interval=_float("MAX_INTERVAL", 60.0),
    )


settings = load_settings()
