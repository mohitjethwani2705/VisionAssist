"""Evaluation with the REAL models (no server needed). Writes eval/results/report-<time>.json and .md

    .venv\\Scripts\\python.exe scripts\\evaluate.py                    # all sections
    .venv\\Scripts\\python.exe scripts\\evaluate.py --only detection ocr sed

Sections
  detection  YOLO presence-level precision/recall on hand-labelled samples (eval/labels.json), latency
  scene      FastVLM scene descriptions: keyword recall, length, latency, TTFT, visual tokens
  vqa        FastVLM answers vs expected keywords (accuracy), latency
  ocr        EasyOCR character error rate on rendered signs (Latin + Devanagari), latency
  asr        faster-whisper WER/CER on Piper-synthesised English/Hindi sentences, language-id accuracy, latency
  sed        PANNs on synthetic siren / smoke alarm / horn / doorbell + noise negatives: accuracy, latency
  translate  MarianMT en->hi / hi->en examples + latency
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from app.assist.config import load_live_settings  # noqa: E402

S = load_live_settings()
LABELS = json.loads((ROOT / "eval" / "labels.json").read_text(encoding="utf-8"))


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s\u0900-\u097F]|[।]", " ", s.lower()).split())


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    return edit_distance(r, h) / max(1, len(r))


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    return edit_distance(r, h) / max(1, len(r))


def lat(xs):
    return {"mean_ms": round(st.fmean(xs), 1), "max_ms": round(max(xs), 1), "n": len(xs)} if xs else None


def load_image(entry):
    import cv2
    if "image" in entry:
        return cv2.imread(str(ROOT / entry["image"]))
    cap = cv2.VideoCapture(str(ROOT / entry["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, entry.get("frame", 0))
    ok, f = cap.read()
    cap.release()
    return f


def name_of(entry):
    return entry.get("image") or f"{entry['video']}#{entry.get('frame', 0)}"


# ----------------------------------------------------------------------------- sections
def ev_detection():
    from app.assist.detector import YoloDetector
    det = YoloDetector(S.yolo_model, S.models_dir, S.yolo_conf, S.yolo_imgsz, extra_weights=S.yolo_extra_model, extra_conf=S.yolo_extra_conf)
    tp = fp = fn = 0
    rows, lats = [], []
    for e in LABELS["images"]:
        img = load_image(e)
        det.detect(img)                                    # warm-up
        ds, ms = det.detect(img)
        lats.append(ms)
        found = {d.name for d in ds}
        present, absent = set(e["present"]), set(e["absent"])
        t, f, n = found & present, found & absent, present - found
        tp, fp, fn = tp + len(t), fp + len(f), fn + len(n)
        rows.append({"image": name_of(e), "detected": sorted(found), "missed": sorted(n), "false_positive": sorted(f)})
    return {"model": det.weights, "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
            "latency": lat(lats), "per_image": rows,
            "note": "presence-level on hand-labelled classes of interest (not COCO mAP)"}


_SERVICE = None


def fastvlm():
    global _SERVICE
    if _SERVICE is None:
        from app.config import settings
        from app.model_service import FastVLMService
        svc = FastVLMService(settings)
        svc.start_loading()
        while svc.state == "loading":
            time.sleep(0.5)
        if svc.state != "ready":
            raise RuntimeError(f"FastVLM failed to load: {svc.error}")
        _SERVICE = svc
    return _SERVICE


def ev_scene():
    from PIL import Image
    from app.assist.detector import YoloDetector, objects_for_prompt
    from app.assist.vlm import SCENE_PROMPT
    svc = fastvlm()
    det = YoloDetector(S.yolo_model, S.models_dir, S.yolo_conf, S.yolo_imgsz, extra_weights=S.yolo_extra_model, extra_conf=S.yolo_extra_conf)
    rows, recalls, inf, ttft, toks = [], [], [], [], []
    for e in LABELS["images"]:
        img = load_image(e)
        ds, _ = det.detect(img)
        prompt = SCENE_PROMPT.format(objects=objects_for_prompt(ds))
        r = svc.submit(Image.fromarray(img[:, :, ::-1]), prompt, max_new_tokens=S.live_max_new_tokens, priority=0, image_size=S.scene_image_size).future.result()
        kws = e.get("scene_keywords", [])
        hit = [k for k in kws if re.search(rf"\b({k})", r.text.lower())]
        recalls.append(len(hit) / max(1, len(kws)))
        inf.append(r.inference_ms); ttft.append(r.ttft_ms); toks.append(r.visual_tokens)
        rows.append({"image": name_of(e), "text": r.text, "keywords_hit": hit, "keywords": kws,
                     "words": len(r.text.split()), "inference_ms": round(r.inference_ms), "ttft_ms": round(r.ttft_ms),
                     "encoder_ms": round(r.encoder_ms), "visual_tokens": r.visual_tokens, "new_tokens": r.new_tokens})
    return {"model": svc.info.get("model"), "keyword_recall": round(st.fmean(recalls), 3), "latency": lat(inf),
            "ttft": lat(ttft), "visual_tokens": toks[0] if toks else None, "per_image": rows}


def ev_vqa():
    from PIL import Image
    from app.assist.detector import YoloDetector, objects_for_prompt
    from app.assist.vlm import clean_answer, vqa_prompt
    svc = fastvlm()
    det = YoloDetector(S.yolo_model, S.models_dir, S.yolo_conf, S.yolo_imgsz, extra_weights=S.yolo_extra_model, extra_conf=S.yolo_extra_conf)
    rows, correct, inf = [], 0, []
    total = 0
    for e in LABELS["images"]:
        img = load_image(e)
        ds, _ = det.detect(img)
        pil = Image.fromarray(img[:, :, ::-1])
        for q in e.get("questions", []):
            prompt = vqa_prompt(q["q"], objects_for_prompt(ds), "none")
            r = svc.submit(pil, prompt, max_new_tokens=S.vqa_max_new_tokens, priority=0, image_size=S.vqa_image_size).future.result()
            r.text = clean_answer(r.text, q["q"])          # same post-processing as the live app
            low = r.text.lower()
            ok = any(re.search(rf"\b{re.escape(k)}\b", low) for k in q["expect"])
            polar = [k for k in q["expect"] if k in ("yes", "no")]
            if polar and re.match(r"\W*(yes|no)\b", low):      # strict: a yes/no answer must start with the right word
                ok = low.lstrip(" \"'*").startswith(polar[0])
            correct += ok
            total += 1
            inf.append(r.inference_ms)
            rows.append({"image": name_of(e), "q": q["q"], "answer": r.text, "correct": ok, "ttft_ms": round(r.ttft_ms)})
    return {"accuracy": round(correct / max(1, total), 3), "n": total, "latency": lat(inf), "per_question": rows,
            "note": "keyword match against expected answer words"}


def ev_ocr():
    from synth import sign
    from app.assist.ocr import EasyOCRReader, script_language
    reader = EasyOCRReader(S.models_dir)
    rows, cers, lats, lang_ok = [], [], [], 0
    n = 0
    for item in LABELS["ocr"]:
        img = sign(item["text"], devanagari=item["script"] == "devanagari")
        if img is None:
            rows.append({"text": item["text"], "skipped": "no font for this script"})
            continue
        reader.read(img) if n == 0 else None
        res = reader.read(img)
        c = cer(item["text"], res["text"])
        cers.append(c); lats.append(res["latency_ms"]); n += 1
        exp_lang = "hi" if item["script"] == "devanagari" else "en"
        lang_ok += res["language"] == exp_lang
        rows.append({"text": item["text"], "read": res["text"], "cer": round(c, 3), "language": res["language"]})
    return {"mean_cer": round(st.fmean(cers), 3) if cers else None, "script_id_accuracy": round(lang_ok / max(1, n), 3),
            "latency": lat(lats), "per_item": rows, "note": "rendered signs on a cluttered background"}


def tts_audio(text: str, lang: str):
    from app.assist.audio import _resample
    from app.assist.speech import PiperEngine
    eng = PiperEngine(S.models_dir / "piper", {"en": S.piper_voice_en, "hi": S.piper_voice_hi})
    if not eng.supports(lang):
        return None
    x, sr = eng.synth(text, lang)
    return _resample(x, sr, 16000)


def ev_asr():
    from app.assist.asr import WhisperASR
    asr = WhisperASR(S.asr_model, S.models_dir, "cpu", S.asr_compute, S.asr_threads, S.asr_beam, S.asr_hindi_model)
    rows, lats, lid = [], [], 0
    wers, cers = [], []
    n = 0
    for item in LABELS["asr"]:
        audio = tts_audio(item["text"], item["lang"])
        if audio is None:
            rows.append({"text": item["text"], "skipped": "no Piper voice"})
            continue
        audio = np.concatenate([np.zeros(4000, np.float32), audio, np.zeros(4000, np.float32)])
        res = asr.transcribe(audio, "auto")
        n += 1
        lats.append(res["latency_ms"])
        lid += res["language"] == item["lang"]
        w, c = wer(item["text"], res["text"]), cer(item["text"], res["text"])
        wers.append(w); cers.append(c)
        rows.append({"ref": item["text"], "hyp": res["text"], "lang": res["language"], "wer": round(w, 3), "cer": round(c, 3),
                     "audio_s": round(res["audio_s"], 2), "latency_ms": round(res["latency_ms"])})
    return {"model": f"faster-whisper {asr.name} {S.asr_compute}", "mean_wer": round(st.fmean(wers), 3) if wers else None,
            "mean_cer": round(st.fmean(cers), 3) if cers else None, "language_id_accuracy": round(lid / max(1, n), 3),
            "latency": lat(lats), "per_item": rows, "note": "speech synthesised with Piper (clean audio; real speech is harder)"}


def ev_asr_load():
    """Same ASR items, idle vs while FastVLM describes scenes non-stop (Deaf captions must not degrade under load)."""
    import threading
    from PIL import Image
    from app.assist.asr import WhisperASR
    import ctranslate2
    asr = WhisperASR(S.asr_model, S.models_dir, "cpu", S.asr_compute, S.asr_threads, S.asr_beam, S.asr_hindi_model)
    items = []
    for item in LABELS["asr"]:
        a = tts_audio(item["text"], item["lang"])
        if a is not None:
            items.append((item, np.concatenate([np.zeros(4000, np.float32), a, np.zeros(4000, np.float32)])))

    def run_all():
        out = []
        for item, a in items:
            r = asr.transcribe(a, "auto")
            out.append({"ref": item["text"], "hyp": r["text"], "lang": r["language"], "cer": round(cer(item["text"], r["text"]), 3),
                        "latency_ms": round(r["latency_ms"])})
        return out
    idle = run_all()
    svc = fastvlm()
    img = Image.fromarray(load_image(LABELS["images"][0])[:, :, ::-1])
    stop, gens = threading.Event(), [0]

    def burn():
        while not stop.is_set():
            svc.submit(img, "Describe this scene in two sentences.", max_new_tokens=60, priority=2,
                       image_size=S.scene_image_size).future.result()
            gens[0] += 1
    th = threading.Thread(target=burn, daemon=True)
    th.start()
    time.sleep(3)
    loaded = run_all()
    stop.set()
    same = sum(a["hyp"] == b["hyp"] for a, b in zip(idle, loaded))
    return {"model": f"faster-whisper {asr.name}", "ctranslate2": ctranslate2.__version__,
            "idle_mean_cer": round(st.fmean(r["cer"] for r in idle), 3) if idle else None,
            "loaded_mean_cer": round(st.fmean(r["cer"] for r in loaded), 3) if loaded else None,
            "identical_transcripts": f"{same}/{len(idle)}", "fastvlm_generations_during_test": gens[0],
            "idle_latency": lat([r["latency_ms"] for r in idle]), "loaded_latency": lat([r["latency_ms"] for r in loaded]),
            "idle": idle, "loaded": loaded}


def ev_sed():
    from synth import SOUNDS, noise
    from app.assist.sound_events import PANNsTagger, interpret
    tagger = PANNsTagger(S.models_dir / "panns" / S.sed_checkpoint, S.models_dir / "panns" / "class_labels_indices.csv")
    win, hop = int(S.sed_window * 16000), int(S.sed_hop * 16000)
    rows, lats, correct, fp = [], [], 0, 0
    for key, fn in SOUNDS.items():
        x = fn() + noise(len(fn()) / 16000, 0.005)
        wins = np.stack([x[i:i + win] for i in range(0, len(x) - win + 1, hop)])
        t0 = time.perf_counter()
        probs = tagger.predict(wins)
        lats.append((time.perf_counter() - t0) * 1000 / len(wins))
        found = set()
        for p in probs:
            hits, _ = interpret(p, tagger, S.sed_threshold_scale)
            found |= {h[0].key for h in hits}
        ok = key in found
        correct += ok
        rows.append({"sound": key, "detected_events": sorted(found), "correct": ok, "top": tagger.top(probs.mean(0), 5)})
    for seed in range(3):                                   # negatives: background noise only
        x = noise(3.0, 0.01 * (seed + 1), seed)
        wins = np.stack([x[i:i + win] for i in range(0, len(x) - win + 1, hop)])
        found = set()
        for p in tagger.predict(wins):
            hits, _ = interpret(p, tagger, S.sed_threshold_scale)
            found |= {h[0].key for h in hits}
        fp += bool(found)
        rows.append({"sound": f"noise-{seed}", "detected_events": sorted(found), "correct": not found})
    return {"model": S.sed_checkpoint, "event_accuracy": round(correct / len(SOUNDS), 3),
            "false_alarm_rate_on_noise": round(fp / 3, 3), "latency_per_window": lat(lats),
            "window_s": S.sed_window, "hop_s": S.sed_hop, "per_item": rows,
            "note": "synthetic sounds: a pipeline sanity check, not a recorded benchmark"}


ESC50 = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
ESC_POS = {"siren": "siren", "car_horn": "horn", "dog": "dog", "crying_baby": "baby_cry", "glass_breaking": "glass_break",
           "door_wood_knock": "knock", "clock_alarm": "alarm"}
ESC_NEG = ["rain", "wind", "footsteps", "keyboard_typing", "vacuum_cleaner", "chirping_birds", "clock_tick", "engine"]


def ev_sed_real(per_class: int = 8):
    """Real recordings: ESC-50 (K. Piczak, CC BY-NC 3.0), downloaded on demand to eval/data/esc50 (not committed)."""
    import csv
    import io
    import urllib.request
    from app.assist.audio import load_wav
    from app.assist.sound_events import PANNsTagger, interpret
    d = ROOT / "eval" / "data" / "esc50"
    d.mkdir(parents=True, exist_ok=True)
    meta = d / "esc50.csv"
    if not meta.exists():
        meta.write_bytes(urllib.request.urlopen(f"{ESC50}/meta/esc50.csv", timeout=60).read())
    rows = list(csv.DictReader(io.StringIO(meta.read_text())))
    picked: dict = {}
    for r in rows:
        c = r["category"]
        if (c in ESC_POS or c in ESC_NEG) and len(picked.setdefault(c, [])) < per_class:
            picked[c].append(r["filename"])
    tagger = PANNsTagger(S.models_dir / "panns" / S.sed_checkpoint, S.models_dir / "panns" / "class_labels_indices.csv")
    win, hop = int(S.sed_window * 16000), int(S.sed_hop * 16000)
    per, tp, n, fa, neg, lats = {}, 0, 0, 0, 0, []
    for c, files in picked.items():
        ok_c = 0
        for f in files:
            p = d / f
            if not p.exists():
                p.write_bytes(urllib.request.urlopen(f"{ESC50}/audio/{f}", timeout=60).read())
            x = load_wav(p)
            wins = np.stack([x[i:i + win] for i in range(0, len(x) - win + 1, hop)])
            t0 = time.perf_counter()
            probs = tagger.predict(wins)
            lats.append((time.perf_counter() - t0) * 1000 / len(wins))
            found = set()
            for pr in probs:
                found |= {h[0].key for h in interpret(pr, tagger, S.sed_threshold_scale)[0]}
            if c in ESC_POS:
                n += 1
                hit = ESC_POS[c] in found
                tp += hit
                ok_c += hit
            else:
                neg += 1
                fa += bool(found)
                ok_c += not found
        per[c] = f"{ok_c}/{len(files)}" + (" detected" if c in ESC_POS else " without false alarm")
    return {"clip_recall": round(tp / max(1, n), 3), "clip_false_alarm_rate": round(fa / max(1, neg), 3),
            "positives": n, "negatives": neg, "latency_per_window": lat(lats), "per_class": per,
            "note": "ESC-50 5 s clips; an event counts if any 1 s window crosses its threshold"}


def ev_translate():
    from app.assist.translate import Translator
    tr = Translator(S.models_dir, S.translate_en_hi, S.translate_hi_en)
    rows = []
    for text in ("There is a person standing in front of you.", "A chair is on your left and a table is on your right.",
                 "The door is visible on the left side of the room."):
        out = tr.translate(text, "en", "hi")
        rows.append({"en": text, "hi": out, "ms": round(tr.last_ms)})
    back = tr.translate("बाहर निकलने का रास्ता", "hi", "en")
    rows.append({"hi": "बाहर निकलने का रास्ता", "en": back, "ms": round(tr.last_ms)})
    return {"examples": rows}


SECTIONS = {"detection": ev_detection, "ocr": ev_ocr, "sed": ev_sed, "sed_real": ev_sed_real, "asr": ev_asr, "asr_load": ev_asr_load, "translate": ev_translate,
            "scene": ev_scene, "vqa": ev_vqa}


def to_md(rep: dict) -> str:
    lines = [f"# VisionAssist evaluation ({rep['time']})", "", f"Hardware: {rep['hardware']['cpu']}, "
             f"{rep['hardware']['physical_cores']} cores, {rep['hardware']['ram_gb']} GB RAM, CUDA={rep['hardware']['cuda']}", ""]
    for k, v in rep["results"].items():
        lines.append(f"## {k}")
        if "error" in v:
            lines.append(f"ERROR: {v['error']}")
        else:
            for kk, vv in v.items():
                if not isinstance(vv, list):
                    lines.append(f"- **{kk}**: {vv}")
            for kk, vv in v.items():
                if isinstance(vv, list):
                    lines.append(f"\n<details><summary>{kk}</summary>\n\n```json\n{json.dumps(vv, ensure_ascii=False, indent=1)}\n```\n</details>")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SECTIONS))
    args = ap.parse_args()
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": S.hardware, "results": {}}
    for name in args.only or list(SECTIONS):
        print(f"== {name}", flush=True)
        t0 = time.time()
        try:
            rep["results"][name] = SECTIONS[name]()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            rep["results"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        r = rep["results"][name]
        print(json.dumps({k: v for k, v in r.items() if not isinstance(v, list)}, ensure_ascii=False, indent=1))
        print(f"   ({time.time() - t0:.0f}s)")
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"report-{stamp}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"report-{stamp}.md").write_text(to_md(rep), encoding="utf-8")
    print(f"\nReport: eval/results/report-{stamp}.md")
