"""Vision-language layer: FastVLM (primary) and a clearly separated fallback.

PRIMARY  FastVLM (apple/ml-fastvlm: FastViTHD encoder -> MLP connector -> Qwen2 LM) via app.model_service.
FALLBACK TemplateFallback: used ONLY when FastVLM is not loaded / failed. It is not a VLM: it phrases the YOLO
         detections and OCR text with fixed templates and is labelled "basic description" in the UI.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

from . import detector as det
from .i18n import POS_EN, object_hi, t

SCENE_PROMPT = (
    "You are the eyes of a blind person. In one or two short sentences, describe what is directly in front of them: "
    "people, obstacles, vehicles, doors, steps and signs, and say whether each is on the left, ahead or on the right. "
    "Do not guess distances and do not mention the image itself. "
    "An object detector reported: {objects}."
)

# The 0.5B model answers a question placed FIRST with step-by-step "To determine ..., we need to ..." reasoning that
# never reaches an answer within the token budget (VQA keyword accuracy 0.5 on the eval set). Context first, question
# last and an explicit "no reasoning" instruction gives direct answers (10/10 on the box test set, ~2.5 s on CPU).
VQA_PROMPT = (
    "Look at the image. Detected objects: {objects}. Visible text: {ocr}.\n"
    "{question}\n"
    "{style} Use left, ahead or right for locations. If it is not visible, say that you cannot see it. "
    "Do not explain your reasoning."
)
VQA_STYLE_YESNO = "Reply in one short sentence that begins with Yes or No."
VQA_STYLE_OPEN = "Reply in one or two short sentences that directly answer the question. Do not begin with Yes or No."


def vqa_prompt(question: str, objects: str, ocr: str) -> str:
    q = question.strip()
    style = VQA_STYLE_YESNO if _YESNO_Q.search(q) else VQA_STYLE_OPEN
    return VQA_PROMPT.format(question=q, objects=objects, ocr=ocr or "none", style=style)


# the small model sometimes keeps going with a second "Answer:" / "Question:" block or a rationale; cut it there
_TAIL = re.compile(r"\s*(?:\b(?:revised\s+)?answer\s*:|\brationale\s*:|\bexplanation\s*:|\bquestion\s*:|"
                   r"\bwhat are the key points|\bto determine\b|\n\s*\d+\.|\*\*).*$", re.I | re.S)
_YESNO_Q = re.compile(r"^\s*(is|are|am|do|does|did|can|could|will|would|should|has|have|was|were|क्या)\b", re.I)


def clean_answer(text: str, question: str = "", max_sentences: int = 2) -> str:
    """Trim a FastVLM answer to what a listener needs: no reasoning preamble, no repeated 'Answer:' blocks."""
    s = " ".join((text or "").split())
    if question and not _YESNO_Q.search(question):           # "Where is the door?" -> drop a stray leading "Yes,"
        s = re.sub(r"^(yes|no)\b[,.]?\s+(?=\w)", "", s, flags=re.I)
    s = re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.I)
    cut = _TAIL.search(s)
    if cut and cut.start() > 0:
        s = s[:cut.start()]
    s = s.strip(" ,;:-")
    sentences = re.split(r"(?<=[.!?])\s+", s)
    s = " ".join(sentences[:max_sentences]).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?":
        s += "."
    return s


@dataclass
class VLMAnswer:
    text: str
    source: str                       # "fastvlm" | "fallback"
    inference_ms: float = 0.0
    ttft_ms: float = 0.0
    encoder_ms: float = 0.0
    visual_tokens: int = 0
    new_tokens: int = 0
    cancelled: bool = False
    extra: dict = field(default_factory=dict)


class TemplateFallback:
    name = "template-fallback (YOLO + OCR, no VLM)"

    def describe(self, dets: list, ocr_text: str = "") -> str:
        s = det.describe(dets, "en") or "No objects were detected clearly. This does not mean the way is clear."
        if ocr_text:
            s += f" Visible text: {ocr_text}."
        return s

    def answer(self, question: str, dets: list, ocr_text: str = "") -> str:
        q = question.lower()
        if any(w in q for w in ("written", "say", "read", "text", "sign", "board", "label")):
            return f"The text says: {ocr_text}." if ocr_text else "I cannot find readable text."
        names = {d.name for d in dets}
        for name in sorted(names, key=len, reverse=True):
            if re.search(rf"\b{re.escape(name)}s?\b", q) or (name == "person" and re.search(r"\b(anyone|anybody|someone|people|person)\b", q)):
                hits = [d for d in dets if d.name == name]
                where = sorted({POS_EN[d.pos] for d in hits})
                n = len(hits)
                what = name if n == 1 else det.plural(name, n)
                return f"Yes, {n} {what} {'is' if n == 1 else 'are'} visible {' and '.join(where)}."
        m = re.search(r"\b(?:where is|where's|is there|are there|find|see)\s+(?:my |a |an |the |any )?([a-z ]+?)\??$", q)
        thing = m.group(1).strip() if m else "that"
        return f"I cannot see {thing} in the current view. I may be missing it."


class VisionLanguage:
    def __init__(self, service, fallback_enabled: bool = True, scene_image_size: int = 0, vqa_image_size: int = 0):
        self.scene_image_size, self.vqa_image_size = scene_image_size, vqa_image_size
        self.service = service                 # app.model_service.FastVLMService (shared with file analysis)
        self.fallback = TemplateFallback() if fallback_enabled else None
        self._current = None
        self._lock = threading.Lock()

    @property
    def primary_ready(self) -> bool:
        return self.service.ready

    @property
    def mode(self) -> str:
        if self.service.ready:
            return "fastvlm"
        if self.service.state == "loading":
            return "loading"
        return "fallback" if self.fallback else "unavailable"

    def _run(self, frame_bgr, prompt: str, max_new_tokens: int, priority: int, image_size: int = 0) -> VLMAnswer:
        from PIL import Image
        img = Image.fromarray(frame_bgr[:, :, ::-1])
        task = self.service.submit(img, prompt, max_new_tokens=max_new_tokens, priority=priority,
                                   image_size=image_size)
        with self._lock:
            self._current = (priority, task)
        try:
            r = task.future.result()
        finally:
            with self._lock:
                if self._current and self._current[1] is task:
                    self._current = None
        if r is None:
            return VLMAnswer("", "fastvlm", cancelled=True)
        return VLMAnswer(r.text, "fastvlm", r.inference_ms, r.ttft_ms, r.encoder_ms, r.visual_tokens, r.new_tokens,
                         r.cancelled)

    def preempt_scene(self) -> None:
        """Cancel a running/queued scene description so a user question goes first."""
        with self._lock:
            cur = self._current
        if cur and cur[0] >= 1:
            cur[1].cancel.set()

    def describe(self, frame_bgr, dets: list, ocr_text: str, max_new_tokens: int) -> VLMAnswer:
        if self.service.ready:
            prompt = SCENE_PROMPT.format(objects=det.objects_for_prompt(dets))
            return self._run(frame_bgr, prompt, max_new_tokens, priority=2, image_size=self.scene_image_size)
        if not self.fallback:
            raise RuntimeError("FastVLM is not available and the fallback is disabled.")
        t0 = time.perf_counter()
        return VLMAnswer(self.fallback.describe(dets, ocr_text), "fallback", (time.perf_counter() - t0) * 1000)

    def answer(self, frame_bgr, question: str, dets: list, ocr_text: str, max_new_tokens: int) -> VLMAnswer:
        if self.service.ready:
            self.preempt_scene()
            prompt = vqa_prompt(question, det.objects_for_prompt(dets), ocr_text)
            ans = self._run(frame_bgr, prompt, max_new_tokens, priority=0, image_size=self.vqa_image_size)
            ans.extra["raw"] = ans.text
            ans.text = clean_answer(ans.text, question)
            return ans
        if not self.fallback:
            raise RuntimeError("FastVLM is not available and the fallback is disabled.")
        return VLMAnswer(self.fallback.answer(question, dets, ocr_text), "fallback")


def similar(a: str, b: str) -> float:
    """Word-set Jaccard similarity, used to avoid re-announcing an unchanged scene."""
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)
