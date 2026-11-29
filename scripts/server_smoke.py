"""HTTP/WebSocket smoke test against a running server (start it first with .\\run.ps1 -NoBrowser).

    .venv\\Scripts\\python.exe scripts\\server_smoke.py --base http://127.0.0.1:8000

Uses whatever camera/microphone the server is configured with (CAMERA_SOURCE / MIC_DEVICE in .env).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time
import urllib.request


def call(base, path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method or ("POST" if data is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
        return r.status, (json.loads(raw) if "json" in r.headers.get("content-type", "") else raw)


async def collect(base, seconds, counts, samples):
    import websockets
    async with websockets.connect(base.replace("http", "ws") + "/ws/live", max_size=None) as ws:
        end = time.time() + seconds
        while time.time() < end:
            try:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.time())))
            except asyncio.TimeoutError:
                break
            if ev.get("replay"):
                continue
            counts[ev["type"]] += 1
            if ev["type"] not in samples and ev["type"] not in ("metrics", "sound_frame", "status"):
                samples[ev["type"]] = {k: ev.get(k) for k in ("text", "answer", "summary", "banner_text", "label",
                                                            "language", "end_to_end_ms", "latency_ms") if k in ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--seconds", type=float, default=40)
    a = ap.parse_args()
    b = a.base.rstrip("/")
    ok = {}
    for path in ("/", "/files", "/static/js/live.js", "/static/css/live.css"):
        s, _ = call(b, path)
        ok[f"GET {path}"] = s == 200
    s, st = call(b, "/api/live/status")
    print("fastvlm:", st["fastvlm"]["state"], "| models:", {k: v["state"] for k, v in st.get("models", {}).items()})
    s, dev = call(b, "/api/live/devices")
    print("microphones:", [d.get("name") for d in dev.get("microphones", [])][:4], "| camera:", dev.get("camera_source"))

    for mode, lang, secs in (("vi", "en", a.seconds), ("deaf", "hi", a.seconds / 2)):
        counts, samples = collections.Counter(), {}

        async def run():
            task = asyncio.create_task(collect(b, secs, counts, samples))
            await asyncio.sleep(0.5)
            await asyncio.to_thread(call, b, "/api/live/start", {"mode": mode, "language": lang})
            if mode == "vi":
                await asyncio.sleep(8)
                await asyncio.to_thread(call, b, "/api/live/ask", {"question": "What is in front of me?"})
                await asyncio.to_thread(call, b, "/api/live/action/objects", {})
                await asyncio.to_thread(call, b, "/api/live/action/read", {})
            await task
        asyncio.run(run())
        if mode == "vi":
            try:
                s, img = call(b, "/api/live/frame.jpg")
                ok["frame.jpg"] = s == 200 and len(img) > 1000
            except Exception:  # noqa: BLE001
                ok["frame.jpg"] = False
        s, m = call(b, "/api/live/metrics")
        s, h = call(b, "/api/live/history?n=20")
        call(b, "/api/live/stop", {})
        print(f"\n== {mode} ({lang}) {secs:.0f}s events:", dict(counts))
        for k, v in samples.items():
            print(f"   [{k}] {json.dumps(v, ensure_ascii=False)[:220]}")
        print("   pipelines:", json.dumps(m.get("pipelines")))
        if mode == "vi":
            ok["vi: detections over WS"] = counts["detections"] > 0
            ok["vi: VQA over WS"] = counts["vqa"] > 0
            ok["vi: speech events"] = counts["speak"] > 0
        else:
            ok["deaf: audio frames over WS"] = counts["sound_frame"] > 0
            ok["deaf: mic samples flowing"] = (m.get("pipelines") or {}).get("audio_samples", 0) > 0
        ok[f"{mode}: history endpoint"] = isinstance(h.get("events"), list)
    print("\n== checks")
    for k, v in ok.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
