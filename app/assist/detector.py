"""Object detection (Ultralytics YOLO) + spatial phrasing in English / Hindi.

Default: ``yolo11n.pt`` (COCO, most accurate small model for people, chairs, tables, vehicles, bags, phones, bottles)
complemented by ``yolov8n-oiv7.pt`` (Open Images V7, 600 classes) for the classes COCO lacks: doors, windows, stairs,
traffic signs, poles ... (see EXTRA_CLASSES). Positions are reported only as left / ahead / right; sizes in the frame are never turned
into distances.
"""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .i18n import (NUM_EN, NUM_HI, OBSTACLE_CLASSES, POS_EN, POS_HI, VEHICLE_CLASSES, object_hi, plural, t)

ALIASES = {"dining table": "table", "cell phone": "mobile phone", "tv": "television", "land vehicle": "vehicle",
           "handbag": "bag", "backpack": "bag", "suitcase": "bag", "tvmonitor": "television", "sofa": "couch",
           "human face": None, "human head": None, "human hand": None, "human arm": None, "human leg": None,
           "human body": None, "human eye": None, "human nose": None, "human mouth": None, "human ear": None,
           "human hair": None, "human beard": None, "human foot": None, "clothing": None, "footwear": None,
           "man": "person", "woman": "person", "boy": "person", "girl": "person", "jeans": None, "jacket": None,
           "shirt": None, "dress": None, "trousers": None, "shorts": None, "skirt": None, "coat": None, "suit": None,
           "house": None, "cupboard": "cabinet", "cabinetry": "cabinet", "tree": None, "plant": None}

# Classes taken from the optional Open-Images model (absent from COCO) to complement the COCO detector.
EXTRA_CLASSES = {"door", "window", "stairs", "traffic sign", "pole", "street light", "fire hydrant", "ladder",
                 "wheelchair", "cabinet", "shelf", "traffic light"}

# speaking order: safety-relevant first
IMPORTANCE = ["person", "car", "bus", "truck", "motorcycle", "bicycle", "vehicle", "stairs", "door", "traffic light",
              "traffic sign", "stop sign", "chair", "table", "bench", "dog", "window", "pole", "bag", "bottle",
              "mobile phone"]


@dataclass
class Detection:
    name: str
    conf: float
    box: tuple[float, float, float, float]      # x1, y1, x2, y2 normalised 0..1
    pos: str                                    # left | ahead | right
    area: float                                 # fraction of the frame
    height: float

    def as_dict(self) -> dict:
        d = asdict(self)
        d["conf"] = round(self.conf, 2)
        d["box"] = [round(v, 3) for v in self.box]
        return d


def position(cx: float) -> str:
    return "left" if cx < 0.38 else ("right" if cx > 0.62 else "ahead")


def make_detection(name: str, conf: float, x1, y1, x2, y2, w, h) -> Detection | None:
    name = name.lower().strip()
    if name in ALIASES:
        name = ALIASES[name]
        if name is None:
            return None
    b = (x1 / w, y1 / h, x2 / w, y2 / h)
    cx = (b[0] + b[2]) / 2
    area = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return Detection(name, float(conf), b, position(cx), area, b[3] - b[1])


def _rank(name: str) -> int:
    return IMPORTANCE.index(name) if name in IMPORTANCE else len(IMPORTANCE)


def group(dets: list[Detection]) -> list[tuple[str, str, int]]:
    """[(name, pos, count)] ordered by importance, then count."""
    c = collections.Counter((d.name, d.pos) for d in dets)
    return sorted(((n, p, k) for (n, p), k in c.items()), key=lambda g: (_rank(g[0]), -g[2], g[1]))


def signature(dets: list[Detection]) -> frozenset:
    return frozenset((n, p, min(k, 3)) for n, p, k in group(dets))


def describe(dets: list[Detection], lang: str = "en", max_groups: int = 4) -> str:
    if not dets:
        return ""
    parts = []
    for name, pos, k in group(dets)[:max_groups]:
        if lang == "hi":
            num = NUM_HI.get(k, str(k))
            verb = "है" if k == 1 else "हैं"
            parts.append(f"{POS_HI[pos]} {num} {object_hi(name)} {verb}।")
        else:
            if k == 1:
                art = "An" if name[0] in "aeiou" else "A"
                parts.append(f"{art} {name} {'is' if name != 'stairs' else 'are'} {POS_EN[pos]}.")
            else:
                parts.append(f"{NUM_EN.get(k, str(k)).capitalize()} {plural(name, k)} are {POS_EN[pos]}.")
    return " ".join(parts)


def objects_for_prompt(dets: list[Detection], max_groups: int = 6) -> str:
    if not dets:
        return "none"
    return ", ".join(f"{k} {plural(n, k)} {POS_EN[p]}" for n, p, k in group(dets)[:max_groups])


def hazards(dets: list[Detection]) -> list[tuple[str, Detection]]:
    """Conservative visual hazard rule: something large in the central path of the frame.

    Returns [(kind, detection)] with kind "vehicle" or "obstacle". Large-in-view is NOT presented as a distance.
    """
    out = []
    for d in dets:
        if d.pos != "ahead":
            continue
        if d.name in VEHICLE_CLASSES and (d.area > 0.12 or d.height > 0.45):
            out.append(("vehicle", d))
        elif d.name in OBSTACLE_CLASSES and d.height > 0.55 and d.box[3] > 0.85:
            out.append(("obstacle", d))
    out.sort(key=lambda kd: (0 if kd[0] == "vehicle" else 1, -kd[1].area))
    return out


def hazard_phrase(kind: str, d: Detection, lang: str) -> str:
    if lang == "hi":
        return t("vehicle_ahead" if kind == "vehicle" else "obstacle_ahead", "hi", obj=object_hi(d.name))
    if kind == "vehicle":
        return t("vehicle_ahead", "en", obj=d.name)
    art = "an" if d.name[0] in "aeiou" else "a"
    return t("obstacle_ahead", "en", obj=f"{art} {d.name}" if d.name != "stairs" else "stairs")


def _weights_path(weights: str, models_dir: Path) -> Path:
    p = Path(weights)
    if not p.is_absolute():
        p = models_dir / "yolo" / weights
    if not p.exists():
        raise FileNotFoundError(f"YOLO weights missing: {p} (run scripts/download_models.py)")
    return p


class YoloDetector:
    def __init__(self, weights: str, models_dir: Path, conf: float = 0.3, imgsz: int = 480, device: str = "cpu",
                 extra_weights: str = "", extra_conf: float = 0.2):
        from ultralytics import YOLO
        p = _weights_path(weights, models_dir)
        self.model = YOLO(str(p))
        self.weights = p.name
        self.extra = None
        if extra_weights:
            pe = _weights_path(extra_weights, models_dir)
            self.extra = YOLO(str(pe))
            self.weights += f" + {pe.name}"
        self.conf, self.extra_conf, self.imgsz, self.device = conf, extra_conf, imgsz, device

    def _run(self, model, frame, conf, keep=None) -> list[Detection]:
        h, w = frame.shape[:2]
        res = model.predict(frame, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False, max_det=40)[0]
        out = []
        if res.boxes is not None:
            for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
                d = make_detection(model.names[int(k)], c, x1, y1, x2, y2, w, h)
                if d and (keep is None or d.name in keep):
                    out.append(d)
        return out

    def detect(self, frame_bgr) -> tuple[list[Detection], float]:
        t0 = time.perf_counter()
        dets = self._run(self.model, frame_bgr, self.conf)
        if self.extra is not None:
            have = {d.name for d in dets}
            dets += [d for d in self._run(self.extra, frame_bgr, self.extra_conf, EXTRA_CLASSES) if d.name not in have]
        return dets, (time.perf_counter() - t0) * 1000
