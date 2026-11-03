# VisionAssist

A local assistive-vision app. Upload a photo or a video and it describes the scene in plain language, shows each description on screen with a timestamp, and reads it aloud. For video, descriptions appear **one after another while the video is being analysed**, not as a single result at the end.

Everything runs on your own computer. No image, frame or text leaves the machine, and there is no cloud fallback.

## How it works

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

## Windows setup (PowerShell)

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

## Configuration (`.env`)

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

## Using it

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

## Speed and honest limits

- On a CPU, one frame takes **a few seconds** (see below), so video is described at a few-second rhythm, not at video frame rate. A larger *Frame every N s* value keeps up better on slower PCs.
- The 0.5B model is small. Descriptions are usually reasonable for the overall scene but can miss details, miscount people, or repeat themselves. Treat them as assistance, **not as a safety system** (do not rely on it for crossing roads or similar).
- Images are processed at the model's fixed 1024 px resolution; there is no resolution setting.
- Speech uses English voices installed in your browser/Windows. On Windows the app also synthesises speech itself (`POST /api/tts`, System.Speech) and plays it through one audio element, so narration continues without extra clicks; on Linux it uses `espeak-ng` if installed, otherwise the browser voice. Edge on Windows offers natural voices; voice availability and quality vary by browser.
- Not included: live camera input, other languages, a GPU path tested on NVIDIA.
- The automated checks so far ran on Linux (headless Chrome + the real model). The PowerShell scripts were written for Windows but have not been run on a Windows machine by their author, so if a step fails, the manual commands above are the fallback.

### Measured latency (real model, CPU, float32)

Measured with `scripts/benchmark.py` on a Linux server with an 8-core Xeon (AVX-512/AMX), which is **faster than a typical laptop with Intel UHD graphics**. Expect your PC to be slower, perhaps 1.5-3x.

| Setup | Images (kitchen sample) | Video frames (street sample) |
|---|---|---|
| 8 threads | mean 3.5 s per image (3.4-3.7 s) | mean 3.9 s per frame, 2.8-4.9 s (16 frames) |
| 4 threads | mean 5.6 s (5.1-5.9 s) | mean 5.6 s, 4.7-6.5 s (4 frames) |

Of that, the vision encoder takes about 1.0 s (8 threads), the first word appears after about 1.4 s, the rest is the language model writing ~50-90 tokens. Model loading takes about 7 s. Run `python scripts/benchmark.py` (with the server running) to measure your own machine.

## API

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

## Project layout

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
