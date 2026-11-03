"""Measure real per-frame FastVLM latency through the running VisionAssist server.

    python scripts/benchmark.py                      # uses the bundled samples
    python scripts/benchmark.py --video my.mp4 --interval 2

Start the server first (run.ps1). Everything is measured by the model service itself
(forward hooks + wall clock), so these are real numbers for the machine it runs on.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def wait_ready(base):
    while True:
        m = requests.get(f"{base}/api/status", timeout=10).json()["model"]
        if m["state"] == "ready":
            return m
        if m["state"] == "error":
            sys.exit(f"Model failed to load: {m['error']}")
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--image", default=str(ROOT / "app/samples/sample-kitchen.jpg"))
    ap.add_argument("--video", default=str(ROOT / "app/samples/sample-street.mp4"))
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--image-runs", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data/benchmark.json"))
    a = ap.parse_args()

    m = wait_ready(a.base)
    print("Model:", json.dumps(m["info"]))
    report = {"model": m["info"], "image": [], "video": []}

    print(f"\nImage x{a.image_runs} ({Path(a.image).name})")
    for i in range(a.image_runs):
        t = time.perf_counter()
        with open(a.image, "rb") as fh:
            r = requests.post(f"{a.base}/api/describe/image", files={"file": (Path(a.image).name, fh, "image/jpeg")}).json()
        r["wall_ms"] = round((time.perf_counter() - t) * 1000)
        report["image"].append(r)
        print(f"  run {i + 1}: total {r['inference_ms']} ms | encoder {r['encoder_ms']} ms | first token {r['ttft_ms']} ms | {r['new_tokens']} tokens | {r['visual_tokens']} visual tokens")

    print(f"\nVideo ({Path(a.video).name}), one frame every {a.interval:g} s")
    with open(a.video, "rb") as fh:
        job = requests.post(f"{a.base}/api/jobs", files={"file": (Path(a.video).name, fh, "video/mp4")}, data={"interval": a.interval}).json()
    if "id" not in job:
        sys.exit(job.get("error", {}).get("message", str(job)))
    t0 = time.perf_counter()
    event = None
    with requests.get(f"{a.base}/api/jobs/{job['id']}/events", stream=True) as resp:
        for line in resp.iter_lines(decode_unicode=True):
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event in ("result", "done"):
                d = json.loads(line[5:])
                if event == "done":
                    break
                d["arrived_s"] = round(time.perf_counter() - t0, 1)
                report["video"].append(d)
                print(f"  t={d['t']:>5.1f}s  arrived at {d['arrived_s']:>5.1f}s  infer {d['inference_ms']:>5} ms  encoder {d['encoder_ms']:>5} ms  first token {d['ttft_ms']:>5} ms  {d['new_tokens']:>3} tok")

    def summ(rows, label):
        if rows:
            v = [r["inference_ms"] for r in rows]
            print(f"{label}: n={len(v)} mean {st.mean(v):.0f} ms, median {st.median(v):.0f} ms, min {min(v)} ms, max {max(v)} ms")
    print()
    summ(report["image"], "Image")
    summ(report["video"], "Video frames")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print("Saved", a.out)


if __name__ == "__main__":
    main()
