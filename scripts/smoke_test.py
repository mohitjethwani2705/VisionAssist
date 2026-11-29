"""End-to-end smoke run with the REAL models and real threads, using recorded inputs instead of devices.

    .venv\\Scripts\\python.exe scripts\\smoke_test.py               # sample video + synthetic audio
    .venv\\Scripts\\python.exe scripts\\smoke_test.py --devices     # real webcam + microphone (speak / make noise)

Visually impaired mode (45 s): camera=app/samples/sample-street.mp4, audio = noise + Piper speech + a siren.
Deaf mode (30 s): same audio. Checks that detections, a FastVLM (or fallback) scene description, a VQA answer,
a siren alert and speech captions all appear, and that audio was never dropped. Prints metrics.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from app.assist.audio import FileAudioSource, _resample  # noqa: E402
from app.assist.config import load_live_settings  # noqa: E402
from app.assist.engine import AssistEngine  # noqa: E402
from app.config import settings  # noqa: E402
from app.model_service import FastVLMService  # noqa: E402
from app.tts import TTSService  # noqa: E402


def build_audio(cfg) -> np.ndarray:
    from synth import noise, siren
    from app.assist.speech import PiperEngine
    parts = [noise(3.0, 0.003)]
    try:
        eng = PiperEngine(cfg.models_dir / "piper", {"en": cfg.piper_voice_en, "hi": cfg.piper_voice_hi})
        for text, lang in (("Is there a person in front of me?", "en"), ("कृपया यहाँ आइए।", "hi")):
            if eng.supports(lang):
                x, sr = eng.synth(text, lang)
                parts += [_resample(x, sr, 16000) * 0.8, noise(2.0, 0.003)]
    except Exception as exc:  # noqa: BLE001
        print("  (no Piper speech in test audio:", exc, ")")
    parts += [siren(3.0), noise(4.0, 0.003)]
    return np.concatenate(parts).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", action="store_true", help="use the real camera and microphone")
    ap.add_argument("--vi-seconds", type=float, default=75)
    ap.add_argument("--deaf-seconds", type=float, default=30)
    args = ap.parse_args()

    cfg = load_live_settings()
    if not args.devices:
        cfg.camera_source = str(ROOT / "app" / "samples" / "sample-street.mp4")
    cfg.tts_engine = "auto"
    print("hardware:", json.dumps(cfg.hardware))
    svc = FastVLMService(settings)
    svc.start_loading()
    audio = None if args.devices else build_audio(cfg)
    factory = None if args.devices else (lambda ring: FileAudioSource(ring, samples=audio, loop=True))
    eng = AssistEngine(svc, TTSService(), cfg, audio_factory=factory)
    counts = collections.Counter()
    firsts = {}

    def listen(ev):
        counts[ev["type"]] += 1
        if ev["type"] not in firsts and ev["type"] not in ("metrics", "status", "sound_frame") or ev["type"] in ("vqa", "heard"):
            firsts[ev["type"]] = ev
            short = {k: v for k, v in ev.items() if k in ("key", "text", "answer", "summary", "banner_text", "language",
                                                          "source", "inference_ms", "ttft_ms", "end_to_end_ms",
                                                          "latency_ms", "message", "component", "engine")}
            print(f"  [{ev['type']}] {json.dumps(short, ensure_ascii=False)}", flush=True)
    eng.bus.sync_listeners.append(listen)

    print("loading models (once)…", flush=True)
    t0 = time.time()
    for name in ("detector", "sed", "asr", "ocr"):
        eng.hub[name].try_get()
        print(f"  {name}: {eng.hub[name].status()}", flush=True)
    while svc.state == "loading" and time.time() - t0 < 300:
        time.sleep(1)
    print(f"  fastvlm: {svc.state} {svc.error or ''} ({time.time() - t0:.0f}s total)", flush=True)

    print(f"\n== Visually impaired mode for {args.vi_seconds:.0f}s", flush=True)
    eng.start("vi", "en")
    time.sleep(min(15, args.vi_seconds / 3))
    eng.ask("Are there people in front of me?")
    if not args.devices:
        # voice query: hold push-to-talk over one full loop of the test audio (it contains a spoken question)
        time.sleep(3)
        print("  (push-to-talk held for one audio loop)", flush=True)
        eng.ptt_start()
        time.sleep(len(audio) / 16000 + 0.5)
        eng.ptt_stop()
    time.sleep(max(0, args.vi_seconds - 15 - (0 if args.devices else len(audio) / 16000 + 3.5)))
    vi_status = eng.status()
    vi_metrics = eng.metrics.snapshot()
    eng.stop(announce=False)

    print(f"\n== Deaf mode (Hindi UI language) for {args.deaf_seconds:.0f}s", flush=True)
    firsts.pop("alert", None); firsts.pop("caption", None)
    eng.start("deaf", "hi")
    time.sleep(args.deaf_seconds)
    deaf_status = eng.status()
    eng.stop(announce=False)
    m = eng.metrics.snapshot()

    print("\n== event counts", dict(counts))
    print("== VI pipelines", json.dumps(vi_status["pipelines"]))
    print("== Deaf pipelines", json.dumps(deaf_status["pipelines"]))
    print("== latency (ms)")
    for k, v in sorted(m["latency_ms"].items()):
        print(f"   {k:28s} mean {v['mean']}  p95 {v['p95']}  n={v['count']}")
    print("== rates", m["rates_per_s"], "\n== system", m["system"])
    print("== errors", vi_status["errors"], deaf_status["errors"])

    checks = {
        "detections": counts["detections"] > 0,
        "scene description": counts["scene"] > 0,
        "vqa answer": counts["vqa"] > 0,
        "voice question (PTT -> ASR -> VQA)": args.devices or (counts["heard"] > 0 and counts["vqa"] >= 2),
        "speech output": counts["speak"] > 0,
        "no pipeline errors": not vi_status["errors"] and not deaf_status["errors"],
        "sound alert": counts["alert"] > 0,
        "captions (deaf)": counts["caption"] > 0 or args.devices,
        "no audio overrun": not vi_metrics["gauges"].get("asr_overrun_samples"),
    }
    print("\n== checks")
    for k, ok in checks.items():
        print(f"   {'PASS' if ok else 'FAIL'}  {k}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
