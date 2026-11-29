"""Download every model the live assistant needs into ./models (one time, needs internet).

    .venv\\Scripts\\python.exe scripts\\download_models.py            # everything
    .venv\\Scripts\\python.exe scripts\\download_models.py --only asr sed

At run time the app is offline (HF_HUB_OFFLINE=1); nothing is fetched while you use it.
FastVLM itself is downloaded by setup.ps1 (checkpoints/llava-fastvithd_0.5b_stage3).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from app.assist.config import load_live_settings  # noqa: E402

S = load_live_settings()
M = S.models_dir

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def fetch(url: str, dest: Path, min_bytes: int = 1000) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  ok   {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get  {url}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "VisionAssist/2.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print(f"\r       {done / 1e6:.1f} MB in {time.time() - t0:.0f}s" + " " * 20)
    if done < min_bytes:
        raise RuntimeError(f"download too small: {url}")
    tmp.replace(dest)


def piper_url(voice: str) -> str:
    lang_region, name, quality = voice.split("-", 2)
    return f"{PIPER_BASE}/{lang_region.split('_')[0]}/{lang_region}/{name}/{quality}/{voice}.onnx"


def hf(repo: str, dest: Path, ignore=("*.h5", "*.msgpack", "*.ot", "rust_model*", "tf_model*", "flax_model*")) -> None:
    from huggingface_hub import snapshot_download
    if (dest / "config.json").exists():
        print(f"  ok   {dest.relative_to(ROOT)}")
        return
    print(f"  get  huggingface.co/{repo}")
    snapshot_download(repo, local_dir=str(dest), ignore_patterns=list(ignore))


def do_yolo():
    print("YOLO object detector")
    for name in filter(None, (S.yolo_model, S.yolo_extra_model)):
        fetch(f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}", M / "yolo" / name, 1_000_000)


def do_sed():
    print("PANNs CNN14 sound events")
    fetch("https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1",
          M / "panns" / S.sed_checkpoint, 100_000_000)
    fetch("https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv",
          M / "panns" / "class_labels_indices.csv", 10_000)


def do_asr():
    for name in dict.fromkeys(filter(None, (S.asr_model, S.asr_hindi_model))):
        print(f"faster-whisper {name}")
        hf(f"Systran/faster-whisper-{name}", M / "whisper" / f"faster-whisper-{name}", ignore=())


def do_translate():
    print("MarianMT translation")
    for repo in (S.translate_en_hi, S.translate_hi_en):
        hf(repo, M / "hf" / repo.replace("/", "--"))


def do_tts():
    print("Piper voices")
    for v in (S.piper_voice_en, S.piper_voice_hi):
        url = piper_url(v)
        fetch(url, M / "piper" / f"{v}.onnx", 1_000_000)
        fetch(url + ".json", M / "piper" / f"{v}.onnx.json", 100)


def do_ocr():
    print("EasyOCR (Hindi + English)")
    import easyocr
    store = M / "easyocr"
    store.mkdir(parents=True, exist_ok=True)
    easyocr.Reader(["hi", "en"], gpu=False, model_storage_directory=str(store),
                   user_network_directory=str(store / "user_network"), download_enabled=True, verbose=True)
    print("  ok   models/easyocr")


STEPS = {"yolo": do_yolo, "sed": do_sed, "asr": do_asr, "translate": do_translate, "tts": do_tts, "ocr": do_ocr}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STEPS), help="subset to download")
    args = ap.parse_args()
    failed = []
    for name in args.only or list(STEPS):
        try:
            STEPS[name]()
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED {name}: {exc}")
            failed.append(name)
    print("\nDone." if not failed else f"\nFinished with failures: {failed} (re-run to retry)")
    sys.exit(1 if failed else 0)
