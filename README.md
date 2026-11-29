# VisionAssist – real-time dual-mode accessibility assistant

FastVLM-based assistant for **visually impaired** and **deaf / hard-of-hearing** users. Everything runs locally on
this Windows PC (no cloud calls at run time).

| Mode | Input | Output |
|---|---|---|
| **1. Visually impaired** | live webcam (+ microphone for voice questions and danger sounds) | spoken + on-screen scene descriptions, detected objects with left/ahead/right, text reading (OCR), visual question answering, spoken warnings |
| **2. Deaf / hard of hearing** | continuous microphone | live captions (English/Hindi), environmental sound descriptions, large colour-coded visual alerts with timestamps, history, optional vibration |

English and Hindi are selectable at any time. The original photo/video describer is still available at `/files`.
What existed before this branch and what was added is documented in [`docs/GAP_ANALYSIS.md`](docs/GAP_ANALYSIS.md).

> VisionAssist is an aid, not a safety device. It never tells the user that a place is safe.

## Quick start (Windows, PowerShell)

```powershell
cd C:\Users\intel\Projects\VisionAssist
Set-ExecutionPolicy -Scope Process Bypass       # only for this window
.\setup.ps1                                     # one time: Python 3.10 venv, packages, FastVLM weights, live models
.\run.ps1                                       # starts http://127.0.0.1:8000 and opens the browser
```

Then choose **Visually Impaired Mode** (key `1`) or **Deaf / Hard-of-Hearing Mode** (key `2`) and press **Start**.

Individual steps, if you prefer:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt      # packages (only into .venv)
.venv\Scripts\python.exe scripts\download_models.py                         # YOLO, faster-whisper, PANNs, EasyOCR, MarianMT, Piper (~1.3 GB)
.venv\Scripts\python.exe -m pytest -q tests                                  # unit/integration tests (no models needed)
.venv\Scripts\python.exe scripts\smoke_test.py                              # end-to-end run with the real models (sample video + test audio)
.venv\Scripts\python.exe scripts\smoke_test.py --devices                    # same, with your real webcam and microphone
.venv\Scripts\python.exe scripts\evaluate.py                                # evaluation report -> eval\results\report-*.md
.\run.ps1
```

Camera and microphone are opened by the Python server (OpenCV DirectShow / PortAudio), not by the browser. If either
is blocked, allow desktop apps in **Settings › Privacy & security › Camera / Microphone**. The home screen's
**Check devices** button lists what the server can open. Without a webcam you can demo Mode 1 with a video file:
set `CAMERA_SOURCE=app/samples/sample-street.mp4` in `.env`.

## Architecture

```
VIDEO (Mode 1 only; frame skipping happens ONLY here)
camera-capture thread ──► LatestFrame (1-slot, drop-oldest)
      │  every frame captured, newest kept
      ▼
vision thread: FrameSampler ─► YOLO every DETECT_INTERVAL s ─► hazard rule ─► AlertManager
      │      change score + object-set change + min/max interval
      ├──► scene-worker (queue size 1) ─► FastVLM (priority 2) ─► EN text ─► MarianMT ─► HI ─► UI + speech
      └──► ocr-worker  (queue size 1) ─► EasyOCR ─► script id ─► translate ─► UI + speech
VQA: push-to-talk span of the audio ring ─► faster-whisper ─► (voice command | question) ─► fresh YOLO + OCR evidence
     ─► FastVLM (priority 0, cancels a running scene description) ─► answer EN/HI ─► UI + speech

AUDIO (both modes; never skipped)
PortAudio callback ─► unbounded hand-off queue ─► audio-writer ─► AudioRingBuffer (120 s, absolute sample index)
      ├─ cursor ─► sound-events: PANNs CNN14 on 1.0 s windows, 0.5 s hop (50 % overlap); falls behind ─► batches windows
      │            ─► AudioSet labels ─► hand-written EN/HI event descriptions ─► AlertManager
      └─ cursor ─► asr-segmenter: energy VAD over every 30 ms frame ─► unbounded segment queue
                   ─► asr-transcriber: faster-whisper (en/hi) ─► captions          (questions jump the queue)

AlertManager (priority 1 critical … 5 caption, per-event cooldown, dedup, confidence thresholds, history)
      ├─ Mode 1 ─► SpeechManager: priority queue, alert interrupts lower-priority speech, repeat, volume, rate
      └─ Mode 2 ─► WebSocket ─► full-screen colour alert, flash, vibration (where the device supports it), history
```

Independence guarantees (checked by `tests/test_independence.py`):

* FastVLM busy for seconds → sound alerts still fire on time; the camera keeps capturing and YOLO keeps running.
* An audio model slower than real time → video keeps running; audio backlog is visible in metrics and is worked
  off by batching; nothing is silently dropped (a consumer more than `RING_SECONDS` behind is counted as an
  overrun and reported).
* Deaf mode never starts the camera pipeline; VI mode does not run continuous captions (the microphone is still
  captured continuously for sound alerts and push-to-talk questions).

Code: `app/assist/` (`engine.py` wires everything; `ringbuffer.py`, `audio.py`, `asr.py`, `sound_events.py`,
`video.py`, `detector.py`, `ocr.py`, `vlm.py`, `translate.py`, `speech.py`, `alerts.py`, `i18n.py`, `metrics.py`,
`hardware.py`, `hub.py`, `config.py`), UI in `app/static/index.html` + `js/live.js` + `css/live.css`.

## Model and framework choices

| Need | Choice | Why |
|---|---|---|
| Vision-language (primary) | **Apple FastVLM** `llava-fastvithd_0.5b_stage3` (apple/ml-fastvlm: FastViTHD encoder → MLP connector → Qwen2-0.5B), PyTorch CPU float32 | the spec's primary model; the 0.5B variant is the only one practical on a 2-core CPU. 256 visual tokens per image |
| Vision fallback | `TemplateFallback` (YOLO + OCR phrased by templates) | used only when FastVLM is not loaded/failed; labelled "basic description" in UI/speech; not a VLM |
| Object detection | **Ultralytics YOLO11n (COCO)** + **YOLOv8n Open Images V7** for door / window / stairs / traffic sign / pole | YOLO11n is the most accurate tiny model for people, chairs, tables, vehicles, bags, phones, bottles; COCO lacks doors, windows and stairs, which the OIV7 model adds. Two small passes per analysed frame |
| OCR | **EasyOCR** (`hi` + `en`) | PyTorch (reuses the installed torch), reads Devanagari and Latin; PaddleOCR would add a second DL framework |
| ASR | **faster-whisper** `base` int8 (`small` on stronger PCs) | multilingual Whisper incl. Hindi, CTranslate2 int8 is ~4x faster than PyTorch Whisper on CPU; language restricted to en/hi (Urdu mapped to Hindi) |
| Sound events | **PANNs CNN14 16 kHz** (AudioSet, 527 classes) | PyTorch, accepts short windows; YAMNet would require TensorFlow next to PyTorch |
| Translation | **MarianMT** Helsinki-NLP `opus-mt-en-hi` / `opus-mt-hi-en` | offline, small; used for FastVLM/VQA/OCR text. Alerts, objects and sounds use hand-written Hindi |
| TTS | **Piper** `en_US-lessac-medium`, `hi_IN-pratham-medium` → Windows SAPI → browser Web Speech | offline neural voices for both languages; fallbacks keep speech working |
| Audio I/O | **sounddevice** (PortAudio) | callback capture into a lossless buffer, simple interruptible playback |
| App | **FastAPI + WebSocket + plain HTML/JS** | the existing app was FastAPI; capture runs server-side in threads, the browser only displays/controls, so no media upload latency and screen readers work with native HTML |

## Configuration

All settings are in `.env` (see `.env.example`). Defaults are picked from the detected hardware: on this PC
(Intel i3-1005G1, 2 cores / 4 threads, no CUDA) the "low" tier is used: YOLO every 1.0 s at 480 px, FastVLM scene
descriptions at most every 12 s and only when the view changed, whisper `base` int8 with 2 threads, beam 1.
With an NVIDIA GPU, set `DEVICE=cuda` for FastVLM; the tier becomes "high".

## Using it

**Visually impaired mode** – fully keyboard/screen-reader operable, large controls, ARIA live regions.

| Key | Action |
|---|---|
| hold `Space` | push-to-talk question (or say "describe", "read", "repeat", "stop"; Hindi: "वर्णन", "पढ़ो", "दोहराओ", "रुको") |
| `D` | describe the scene now |
| `R` | read visible text |
| `O` | list detected objects |
| `A` | repeat the last response |
| `S` | stop speaking |
| `Esc` | close an alert |

Scene descriptions are spoken only when the view changes; unchanged scenes are not repeated. Warnings
("Warning! A vehicle horn is sounding nearby.", "Warning! There appears to be a chair in front of you.") interrupt
ordinary speech. An answer interrupted by a warning is repeated afterwards.

**Deaf / hard-of-hearing mode** – captions in large type with timestamps and language tag, "Sounds around you"
history, full-screen alerts coloured by priority (red = critical: siren, fire/smoke alarm, glass breaking,
screaming, alarm; orange = hazard: horn, vehicle; blue = important: doorbell, knocking, baby crying, phone, dog,
appliance beeps, crowd). Critical alerts flash and vibrate (vibration only on devices whose browser supports it, e.g.
Android Chrome opening the page over the LAN; desktop browsers ignore it).

**Metrics** (expand "Performance metrics" or `GET /api/live/metrics`): camera FPS, vision (YOLO) FPS, frames seen vs
analysed, YOLO/OCR/FastVLM latency, TTFT, visual tokens, scene and VQA end-to-end latency, ASR latency and
end-of-speech→caption latency, sound-event detection latency and backlog, audio level, CPU %, process memory, GPU
(n/a without CUDA).

## Live API

| Method + path | Purpose |
|---|---|
| `GET /api/live/status` | mode, devices, model states, pipeline counters, settings |
| `POST /api/live/start` `{"mode":"vi"|"deaf","language":"en"|"hi"}` / `POST /api/live/stop` | control |
| `POST /api/live/settings` | language, volume, rate, auto_describe, auto_ocr, captions, intervals |
| `POST /api/live/ask` `{"question":"..."}` | text question |
| `POST /api/live/ptt/start`, `/ptt/stop` | push-to-talk |
| `POST /api/live/action/{describe|read|objects|repeat|silence}` | quick actions |
| `GET /api/live/history`, `/api/live/metrics`, `/api/live/devices?probe_cameras=true` | info |
| `GET /api/live/preview.mjpg`, `/api/live/frame.jpg` | camera preview |
| `WS /ws/live` | event stream (scene, detections, ocr, vqa, caption, sound_event, alert, speak, metrics, …) |

## Tests and evaluation

* `pytest -q tests` – 27 tests without model weights: lossless ring buffer and overlapping windows, overrun
  accounting, VAD, sound-event batching catch-up, alert priority/cooldown/dedup, frame sampler (unchanged scenes
  are not re-described), spatial EN/HI phrasing, hazard wording (no distance claims), speech priority / interrupt /
  repeat / Hindi fallback, template fallback grounding, and end-to-end engine tests proving the audio and video
  pipelines do not block each other.
* `scripts/smoke_test.py` – real models, real threads, sample video + test audio (Piper speech + siren).
* `scripts/evaluate.py` – real-model evaluation: object detection precision/recall (hand-labelled samples in
  `eval/labels.json`), FastVLM scene keyword recall / latency / TTFT / visual tokens, VQA accuracy, OCR CER and
  script id, ASR WER/CER + language id (Piper-synthesised EN/HI), sound events on synthetic siren/smoke alarm and
  on real ESC-50 recordings (downloaded on demand, CC BY-NC), translation examples.

MEASURED_PLACEHOLDER

## Limitations (honest)

* **CPU only.** The PC has Intel UHD graphics, which PyTorch cannot use; FastVLM takes several seconds per
  description, so descriptions are event-driven and spaced, and a VQA answer takes seconds, not milliseconds.
* FastVLM 0.5B is small: it can miss details or miscount. YOLO evidence is added to the prompt and the UI shows the
  evidence used for each answer, but answers can still be wrong.
* Hindi scene descriptions and VQA answers are machine-translated from FastVLM's English output (MarianMT quality is
  moderate). Hindi questions are translated to English first. Alerts, object and sound phrases are hand-written.
* OCR language identification is by script (Devanagari → Hindi, Latin → English), not true language detection.
* Sound events: real-recording recall about 86 % and false alarms about 5 % on ESC-50 clips (see evaluation); horns
  and glass breaking are the weakest. Thresholds are in `app/assist/i18n.py` and scaled by `SED_THRESHOLD_SCALE`.
* "Approaching vehicle" is only inferred from vehicle sounds or a vehicle that appears large in the centre of the
  camera view; there is no speed/distance estimation and no distances are ever stated.
* The visual hazard rule is conservative and can miss obstacles; absence of warnings never means safety.
* Vibration works only where the browser exposes `navigator.vibrate` (not desktop Windows browsers).
* In Mode 1, speech from the PC speakers can be picked up by the microphone; continuous captions are therefore off
  in Mode 1 and questions use push-to-talk (speech output is stopped while you hold the button).

## Licences

FastVLM code and weights: Apple (see `ml-fastvlm/LICENSE`, `LICENSE_MODEL`; research use). YOLOv8 weights: AGPL-3.0
(Ultralytics). PANNs: MIT. Whisper / faster-whisper: MIT. EasyOCR: Apache-2.0. MarianMT opus-mt: CC-BY 4.0.
Piper voices: see each voice's model card. ESC-50 (evaluation only, not redistributed): CC BY-NC 3.0.

---

## File analysis (original feature, `/files`)

### How it works

```
Image / video frame -> FastViTHD vision encoder -> MLP projector -> Qwen2 language model -> description
```

| Stage | In this project |
|---|---|
| Model | [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm), checkpoint `llava-fastvithd_0.5b_stage3` (622 M parameters) |
| Vision encoder | FastViTHD (`mobileclip_l_1024`, 125 M), 1024 px input, 256 visual tokens per image |
| Projector | `mlp2x_gelu` (3.6 M) |
| Language model | Qwen2 0.5B (24 layers, 494 M) |
| Inference | PyTorch on CPU, float32, greedy decoding, loaded once at start-up |
| Server | FastAPI + one inference worker thread with a priority queue |
| Video | OpenCV extracts one frame every N seconds; results are streamed to the browser with Server-Sent Events |
| Speech | the browser's built-in Web Speech API (no extra download) |
| Front end | plain HTML / CSS / JavaScript, no build step |

There are no canned or mocked answers anywhere. If the model cannot load or a frame cannot be analysed, the page shows a clear error instead.

### Windows setup (PowerShell)

You need Windows 10/11 with internet access for the first setup (about 1.2 GB of model weights plus about 1 GB of Python packages). No NVIDIA GPU is needed. Your existing Python 3.12 / 3.13 is left alone.

FastVLM's pinned libraries (for example `numpy 1.26`, `transformers 4.48`) need **Python 3.10**, so the setup installs it with [uv](https://docs.astral.sh/uv/):

```powershell
cd path\to\VisionAssist
Set-ExecutionPolicy -Scope Process Bypass     # only for this window
.\setup.ps1
.\run.ps1
```

`setup.ps1` does the following, and can be re-run safely:

1. installs `uv` if it is missing
2. `uv python install 3.10`
3. `uv venv --python 3.10 .venv`
4. `git clone https://github.com/apple/ml-fastvlm` (a zip download is used if git is missing)
5. `uv pip install -r requirements.txt`, then `uv pip install --no-deps -e ml-fastvlm` (the editable install of the official repo)
6. downloads and unzips `llava-fastvithd_0.5b_stage3` into `checkpoints\`
7. creates `.env` from `.env.example`

`run.ps1` starts the server and opens <http://127.0.0.1:8000>. The header shows the model status while it loads (a few seconds to half a minute).

Manual equivalent, if you prefer typing the steps:

```powershell
winget install --id=astral-sh.uv -e          # or: irm https://astral.sh/uv/install.ps1 | iex
uv python install 3.10
uv venv --python 3.10 .venv
git clone https://github.com/apple/ml-fastvlm.git
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --no-deps -e ml-fastvlm
# download https://ml-site.cdn-apple.com/datasets/fastvlm/llava-fastvithd_0.5b_stage3.zip
# and unzip it so that checkpoints\llava-fastvithd_0.5b_stage3\config.json exists
copy .env.example .env
.\run.ps1
```

**Deviation from the upstream instructions:** `ml-fastvlm`'s own `pyproject.toml` also pins training and demo packages (gradio, deepspeed, coremltools, bitsandbytes) that are not needed for inference and often fail to build on Windows. They are skipped (`--no-deps`); the packages inference needs are listed in `requirements.txt`.

### Configuration (`.env`)

Paths may be relative to the project folder, so the repository and weights can live anywhere.

| Key | Default | Meaning |
|---|---|---|
| `FASTVLM_REPO` | `ml-fastvlm` | folder of the cloned apple/ml-fastvlm |
| `MODEL_PATH` | `checkpoints/llava-fastvithd_0.5b_stage3` | checkpoint folder |
| `DEVICE` | `cpu` | `cpu`, `cuda` or `mps` (an unavailable device gives an error, never a silent switch) |
| `DTYPE` | `float32` | `float32` is the safe choice on any CPU |
| `THREADS` | `0` | PyTorch CPU threads (0 = automatic). Try your physical core count if the PC feels sluggish |
| `MAX_NEW_TOKENS` | `90` | length cap for one description |
| `REPETITION_PENALTY` | `1.15` | reduces repeated sentences from the small model |
| `PROMPT` | blind-user prompt | override the built-in prompt |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | where the server listens (keep `127.0.0.1` to stay local-only) |
| `MAX_IMAGE_MB`, `MAX_VIDEO_MB`, `MAX_VIDEO_SECONDS`, `MAX_FRAMES` | 15, 200, 600, 400 | upload limits |

### Using it

1. Drop a **JPG, JPEG, PNG or MP4** onto the page (or click to browse, or try *Kitchen photo* / *Street video*).
2. Press **Analyze**. Images give one description. For video, choose *Frame every N s* first; every N seconds of video is described in turn.
3. The **Live description** card shows the newest description (its words appear as the model writes them) with the time it took. The **History** card keeps every description with its video timestamp. Click a timestamp to jump the video to that moment. *Save transcript* downloads the history as text.
4. **Pause analysis / Resume / Stop** control the running video job. *Video waits for descriptions* keeps the picture at the point being described; untick it to let the video play freely.
5. **Narration**: Play, Pause, Resume and Stop, speed and volume sliders, a voice picker, *Auto-narrate* (speaks each new description; if descriptions arrive faster than they can be spoken, only the newest are kept) and *Say the time* (prefix the video timestamp).

Modes (top left): **Blind** = audio first, auto-narrate on, speech starts sentence by sentence as the description is typed. **Deaf** = text first, large captions, no automatic speech.

Status pills: model *loading / ready / error*, job *Ready / Processing / Paused / Completed / Stopped*, and *Processed locally*.

Accessibility: everything works from the keyboard, live regions announce new descriptions to screen readers, a high-contrast theme and A- / A+ text sizing are in the header.

| Key | Action | Key | Action |
|---|---|---|---|
| `U` | choose a file | `N` | narration: play / pause / resume |
| `A` | analyze | `M` | stop narration |
| `P` | pause / resume analysis | `1` `2` | Blind / Deaf |
| `S` | stop analysis | `H` | high contrast |
| `C` | clear | `+` `-` | text size |
| `?` | show shortcuts | | |

### Speed and honest limits

- On a CPU, one frame takes **a few seconds** (see below), so video is described at a few-second rhythm, not at video frame rate. A larger *Frame every N s* value keeps up better on slower PCs.
- The 0.5B model is small. Descriptions are usually reasonable for the overall scene but can miss details, miscount people, or repeat themselves. Treat them as assistance, **not as a safety system** (do not rely on it for crossing roads or similar).
- Images are processed at the model's fixed 1024 px resolution; there is no resolution setting.
- Speech uses English voices installed in your browser/Windows. On Windows the app also synthesises speech itself (`POST /api/tts`, System.Speech) and plays it through one audio element, so narration continues without extra clicks; on Linux it uses `espeak-ng` if installed, otherwise the browser voice. Edge on Windows offers natural voices; voice availability and quality vary by browser.
- Not included: live camera input, other languages, a GPU path tested on NVIDIA.
- The automated checks so far ran on Linux (headless Chrome + the real model). The PowerShell scripts were written for Windows but have not been run on a Windows machine by their author, so if a step fails, the manual commands above are the fallback.

#### Measured latency (real model, CPU, float32)

Measured with `scripts/benchmark.py` on a Linux server with an 8-core Xeon (AVX-512/AMX), which is **faster than a typical laptop with Intel UHD graphics**. Expect your PC to be slower, perhaps 1.5-3x.

| Setup | Images (kitchen sample) | Video frames (street sample) |
|---|---|---|
| 8 threads | mean 3.5 s per image (3.4-3.7 s) | mean 3.9 s per frame, 2.8-4.9 s (16 frames) |
| 4 threads | mean 5.6 s (5.1-5.9 s) | mean 5.6 s, 4.7-6.5 s (4 frames) |

Of that, the vision encoder takes about 1.0 s (8 threads), the first word appears after about 1.4 s, the rest is the language model writing ~50-90 tokens. Model loading takes about 7 s. Run `python scripts/benchmark.py` (with the server running) to measure your own machine.

### API

| Method and path | Purpose |
|---|---|
| `GET /api/status` | model state and info, current job |
| `GET /api/samples` | bundled sample files |
| `POST /api/describe/image` | one image, waits for the description (multipart `file`) |
| `POST /api/jobs` | start an image or video job (`file`, `interval` seconds) |
| `GET /api/jobs/{id}/events` | Server-Sent Events: `status`, `partial`, `result`, `error`, `done` (supports `Last-Event-ID`) |
| `POST /api/jobs/{id}/pause`, `/resume`, `/stop` | control a job |
| `GET /api/jobs/{id}/thumb/{n}` | thumbnail of analysed frame n |
| `DELETE /api/jobs/{id}` | remove a job |

Errors are JSON: `{"error": {"code": "...", "message": "..."}}` (400 wrong type or damaged file, 413 too large, 422 unreadable / too long, 503 model loading or failed). Uploads are checked by extension, file signature and by actually opening them, and are deleted after analysis.

### Project layout

```
app/            FastAPI server (main.py), model service, job manager, config
app/static/     the web page (index.html, css, js, self-hosted fonts)
app/samples/    sample photo and video (credits in CREDITS.md)
scripts/        benchmark.py
setup.ps1       one-time Windows setup
run.ps1         start the app
run_dev.sh      Linux/macOS helper
```

Fonts: IBM Plex Sans, IBM Plex Mono and Fraunces (SIL Open Font License), served locally. FastVLM is Apple's research model; check the licence in the `ml-fastvlm` repository and on the checkpoint before using it beyond personal or research use.
