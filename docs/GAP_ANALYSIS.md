# Gap analysis: existing VisionAssist vs. the dual-mode specification

Audit of `main` at `f2f9fcb` (before branch `feature/dual-mode-assistant`). Target PC: DESKTOP-4EVAKRM,
Intel Core i3-1005G1 (2 cores / 4 threads), 24 GB RAM, Intel UHD graphics (no CUDA), Windows, Python 3.10 venv.

Legend: **Works** = present and functional, **Partial** = present but does not meet the spec, **Missing** = absent.

## What already existed

| Area | Status | Notes |
|---|---|---|
| FastVLM (apple/ml-fastvlm, FastViTHD + MLP connector + Qwen2-0.5B) | **Works** | `app/model_service.py`: loads `llava-fastvithd_0.5b_stage3` once, single worker thread with a priority queue, forward hooks measure encoder time, TTFT, visual-token count (256), tokens/s; cancellable via `StoppingCriteria`. Reused unchanged in spirit. |
| Image / video upload description | **Works** | `app/jobs.py` + SSE. Video frames sampled every N s (fixed interval only, no change detection). Kept as the "File analysis" page. |
| Web UI | **Partial** | Single upload page with Blind/Deaf toggles, keyboard shortcuts, live regions, high contrast. No home screen, no live modes. |
| TTS | **Partial** | Windows SAPI via a PowerShell worker, English voices only; browser plays WAV. No priority, no interruption by alerts, no Hindi. |
| Benchmark | **Partial** | `scripts/benchmark.py` measures FastVLM latency only. |
| Setup / run scripts | **Works** | `setup.ps1`, `run.ps1` (uv + Python 3.10). |

## Spec requirements and gaps

| Spec section | Requirement | Before | Done on this branch |
|---|---|---|---|
| 3.1 | Live camera stream, continuous capture | Missing | `assist/video.py` capture thread (DirectShow on Windows), latest-frame slot, MJPEG preview |
| 3.1 | Intelligent frame skipping (configurable, change-driven), video only | Partial (fixed interval for uploads) | `assist/sampler.py`: motion/scene-change score + min/max intervals + object-set change; never touches audio |
| 3.2 | FastVLM primary + clearly separated fallback | Partial (no fallback) | `assist/vlm.py`: FastVLM adapter (primary) + `TemplateFallback` built from detections/OCR when FastVLM is unavailable, clearly labelled in UI |
| 3.3 | Concise EN/HI scene descriptions, spatial relations, no repeat of unchanged scenes | Partial (EN only, no dedup) | live prompt + similarity-based suppression + Hindi via translation |
| 3.4 | Object detection with location, counts, relations | Missing | `assist/detector.py`: Ultralytics YOLOv8n-OIV7 (600 classes incl. door, window, stairs, traffic light) with left/ahead/right + EN/HI phrasing; no distance claims |
| 3.5 | OCR + language id + translation + TTS | Missing | `assist/ocr.py`: EasyOCR (`en`+`hi`), script-based language id, MarianMT translation, spoken |
| 3.6 | VQA by voice/text grounded on latest frame + detections + OCR | Missing | `assist/engine.py` VQA: push-to-talk uses the continuous mic ring buffer, FastVLM prompt includes detector/OCR evidence; preempts scene descriptions; honest "not visible / not sure" |
| 3.7 | EN/HI TTS, no overlap, alert priority, volume, interrupt, repeat | Partial | `assist/speech.py`: priority speech queue, alert interrupts, repeat last, volume/rate; Piper (EN+HI) → SAPI → none |
| 4.1 | Continuous mic, no chunk skipping | Missing | `assist/audio.py` + `assist/ringbuffer.py`: callback → lossless queue → ring buffer with per-consumer cursors; overflow counted, never silent |
| 4.2 | ASR EN/HI, segmentation, language id, captions | Missing | `assist/asr.py`: energy VAD segmenter + faster-whisper (multilingual, language restricted to en/hi), hallucination filters |
| 4.3/4.4 | Environmental sound events, thresholds, dedup, timestamps, natural EN/HI text | Missing | `assist/sound_events.py`: PANNs CNN14 (16 kHz, AudioSet 527 classes), overlapping windows, backlog batching, mapped to hand-written EN/HI descriptions |
| 4.5 | Large visual alerts, colours, icons, timestamps, vibration, history | Missing | Live UI alert banner + screen flash + `navigator.vibrate` where supported + history |
| 5 | Cross-modal alert priority, cooldowns, dedup, never claim safety | Missing | `assist/alerts.py`: 5 priority levels, per-key cooldown, dedup, history; spoken in VI mode, displayed in Deaf mode |
| 6 | Independent concurrent audio/video pipelines | Missing | separate threads: video capture, sampler/detector, FastVLM worker, OCR, audio capture, SED worker, ASR worker, speech; bounded queues for video, lossless for audio; tested in `tests/test_independence.py` |
| 7 | Home screen with two modes, permissions, language, start/stop, status, settings, history | Missing | `static/index.html` home + mode screens (`static/js/live.js`); old upload page moved to `/files` |
| 8 | Documented model/framework choices | Partial | README "Model choices" section |
| 9 | Metrics (FPS, latencies, CPU/GPU/mem), hardware-aware defaults | Partial | `assist/metrics.py`, `assist/hardware.py`, `/api/live/metrics`, metrics panel |
| 10 | Evaluation + tests | Missing | `tests/` (pytest, no models needed) + `scripts/evaluate.py` (real models: detection P/R, OCR CER, VQA, ASR WER, SED accuracy, latency/TTFT/visual tokens) |

## Known limitations that remain (see README)

* CPU-only on this PC (no CUDA on Intel UHD): FastVLM takes several seconds per description, so scene descriptions are
  event-driven and spaced, not continuous.
* Hindi scene/VQA text is FastVLM English output machine-translated (MarianMT opus-mt-en-hi); sound/object/alert
  phrases are hand-written Hindi.
* Not a safety device: the app never states that the surroundings are safe.
