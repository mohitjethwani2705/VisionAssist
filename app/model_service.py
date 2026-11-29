"""FastVLM inference service.

Pipeline (unchanged from Apple's implementation, see Fig. 1 of the project report):

    image -> FastViTHD vision encoder -> projector (MLP connector) -> Qwen2 LLM -> text

All of the model code comes from the official `apple/ml-fastvlm` repository (package `llava`).
This module only loads the checkpoint once, serialises requests on a single worker thread and
measures timings with forward hooks. It never fabricates output and never talks to the network.
"""
from __future__ import annotations

import itertools
import logging
import queue
import re
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import Settings

log = logging.getLogger("visionassist.model")


class ModelNotReady(RuntimeError):
    pass


@dataclass
class Task:
    image: object                      # PIL.Image
    prompt: str
    max_new_tokens: int
    cancel: threading.Event = field(default_factory=threading.Event)
    on_partial: Optional[Callable[[str], None]] = None
    image_size: int = 0                # 0 = service default (VLM_IMAGE_SIZE or native 1024)
    future: Future = field(default_factory=Future)


@dataclass
class Result:
    text: str
    cancelled: bool
    truncated: bool
    inference_ms: float
    encoder_ms: float
    ttft_ms: float
    new_tokens: int
    tokens_per_s: float
    visual_tokens: int


# The 0.5B model sometimes drifts into inventing a follow-up quiz ("Question: ... Answer: ...").
# We stop generating when that starts and drop the drift from the model's own text.
_DRIFT = re.compile(r"(\*\*\s*)?\b(Question|Answer)\s*\d*\s*[:：]|\*\*\s*(Question|Answer)|\n\s*\n\s*\n", re.I)
_SENTENCE_END = re.compile(r"[.!?]['\")\]]?(\s|$)")


def _tidy(text: str, hit_limit: bool) -> tuple[str, bool]:
    m = _DRIFT.search(text)
    if m and m.start() > 15:
        text, hit_limit = text[: m.start()], False
    text = re.sub(r"\s+", " ", text).strip()
    if not hit_limit:
        return text, False
    # Generation stopped at the token cap: cut back to the last complete sentence (still real model text).
    last = None
    for m in _SENTENCE_END.finditer(text):
        last = m.end()
    if last and last >= 20:
        return text[:last].strip(), True
    return text, True


class FastVLMService:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.state = "idle"            # idle | loading | ready | error
        self.error: Optional[str] = None
        self.hint: Optional[str] = None
        self.stage = "Waiting to start"
        self.load_seconds: Optional[float] = None
        self.info: dict = {}
        self._q: "queue.PriorityQueue" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._model = self._tok = self._proc = None
        self._native_size = 1024
        self._dtype = None
        self._timing: dict = {}
        self._busy = False
        self._worker: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.completed = 0

    # ------------------------------------------------------------------ loading
    def start_loading(self) -> None:
        with self._lock:
            if self.state in ("loading", "ready"):
                return
            self.state, self.error, self.hint = "loading", None, None
        threading.Thread(target=self._load, name="fastvlm-loader", daemon=True).start()

    def _fail(self, message: str, hint: str | None = None) -> None:
        log.error("Model load failed: %s", message)
        self.state, self.error, self.hint = "error", message, hint

    def _load(self) -> None:
        t0 = time.time()
        cfg = self.cfg
        try:
            self.stage = "Importing PyTorch"
            import torch

            if cfg.threads > 0:
                torch.set_num_threads(cfg.threads)

            self.stage = "Locating apple/ml-fastvlm"
            try:
                import llava  # noqa: F401  (installed with `pip install -e ml-fastvlm`)
            except ImportError:
                if (cfg.repo_path / "llava").is_dir():
                    sys.path.insert(0, str(cfg.repo_path))
                else:
                    return self._fail(
                        f"The FastVLM code (apple/ml-fastvlm) was not found at {cfg.repo_path}.",
                        "Run setup.ps1, or clone https://github.com/apple/ml-fastvlm and set FASTVLM_REPO in .env.",
                    )
            if not (cfg.model_path / "config.json").is_file() or not list(cfg.model_path.glob("*.safetensors")) + list(
                cfg.model_path.glob("*.bin")
            ):
                return self._fail(
                    f"FastVLM weights were not found in {cfg.model_path}.",
                    "Run setup.ps1 (downloads llava-fastvithd_0.5b_stage3 from Apple) or set MODEL_PATH in .env.",
                )

            from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX  # noqa: F401
            from llava.model.builder import load_pretrained_model
            from llava.utils import disable_torch_init

            device = cfg.device
            if device == "cuda" and not torch.cuda.is_available():
                return self._fail("DEVICE=cuda was requested but no CUDA GPU is available.", "Set DEVICE=cpu in .env.")
            if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                return self._fail("DEVICE=mps was requested but MPS is not available.", "Set DEVICE=cpu in .env.")

            self.stage = "Loading FastViTHD + projector + Qwen2 weights"
            disable_torch_init()
            name = cfg.model_path.name if "llava" in cfg.model_path.name.lower() else "llava-fastvithd"
            from app.assist.hub import TORCH_LOAD_LOCK  # see note there: from_pretrained flips the global dtype
            with TORCH_LOAD_LOCK:
                tok, model, proc, _ = load_pretrained_model(str(cfg.model_path), None, name, device=device)

            self._dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(
                cfg.dtype, torch.float32
            )
            if model.dtype != self._dtype:
                self.stage = f"Converting to {cfg.dtype}"
                model = model.to(self._dtype)
            model.eval()
            model.generation_config.pad_token_id = tok.pad_token_id
            self._native_size = int(proc.crop_size.get("height", 1024)) if isinstance(proc.crop_size, dict) else 1024
            self._tok, self._model, self._proc = tok, model, proc

            inner = model.get_model()
            tower, projector = inner.get_vision_tower(), inner.mm_projector
            tower.register_forward_pre_hook(lambda m, a: self._timing.__setitem__("enc_start", time.perf_counter()))
            tower.register_forward_hook(lambda m, a, o: self._timing.__setitem__("enc_end", time.perf_counter()))
            projector.register_forward_hook(
                lambda m, a, o: self._timing.__setitem__("visual_tokens", int(o.shape[-2]) if o.dim() >= 2 else 0)
            )

            def n_params(mod) -> int:
                return sum(p.numel() for p in mod.parameters())

            total = n_params(model)
            vision, proj = n_params(tower), n_params(projector)
            self.info = {
                "model": cfg.model_path.name,
                "architecture": type(model).__name__,
                "vision_tower": str(getattr(model.config, "mm_vision_tower", "FastViTHD")),
                "projector": str(getattr(model.config, "mm_projector_type", "mlp")),
                "llm": "Qwen2 (%d layers, hidden %d)" % (model.config.num_hidden_layers, model.config.hidden_size),
                "params_total_m": round(total / 1e6, 1),
                "params_vision_m": round(vision / 1e6, 1),
                "params_projector_m": round(proj / 1e6, 1),
                "params_llm_m": round((total - vision - proj) / 1e6, 1),
                "device": device,
                "dtype": cfg.dtype,
                "threads": torch.get_num_threads(),
                "torch": torch.__version__,
                "offline": True,
            }
            self.load_seconds = round(time.time() - t0, 1)
            self._worker = threading.Thread(target=self._work, name="fastvlm-worker", daemon=True)
            self._worker.start()
            self.state, self.stage = "ready", "Model ready"
            log.info("FastVLM ready in %.1fs: %s", self.load_seconds, self.info)
        except MemoryError:
            self._fail("Not enough memory to load the model.", "Close other programs and restart. The 0.5B model needs ~3 GB RAM in float32.")
        except Exception as exc:  # noqa: BLE001
            log.exception("model load failed")
            self._fail(f"{type(exc).__name__}: {exc}", "See the server console for the full traceback.")

    # ------------------------------------------------------------------ public API
    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def queue_size(self) -> int:
        return self._q.qsize()

    def submit(self, image, prompt: str, *, max_new_tokens: int, priority: int = 1,
               on_partial: Callable[[str], None] | None = None, image_size: int = 0) -> Task:
        if not self.ready:
            raise ModelNotReady(self.error or "The model is still loading.")
        task = Task(image=image, prompt=prompt, max_new_tokens=max_new_tokens, on_partial=on_partial,
                    image_size=image_size)
        self._q.put((priority, next(self._seq), task))
        return task

    # ------------------------------------------------------------------ worker
    def _work(self) -> None:
        while True:
            _, _, task = self._q.get()
            if task.cancel.is_set():
                task.future.set_result(None)
                continue
            self._busy = True
            try:
                task.future.set_result(self._infer(task))
                self.completed += 1
            except BaseException as exc:  # noqa: BLE001
                log.exception("inference failed")
                task.future.set_exception(exc)
            finally:
                self._busy = False

    def _infer(self, task: Task) -> Result:
        import torch
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token
        from transformers import StoppingCriteria, StoppingCriteriaList

        model, tok, proc = self._model, self._tok, self._proc
        img = task.image.convert("RGB")

        conv = conv_templates["qwen_2"].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + task.prompt)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tok, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
        ids = ids.to(model.device)

        t0 = time.perf_counter()
        self._timing = {}
        stamps = {"first": None}

        class Watch(StoppingCriteria):
            def __call__(self_inner, input_ids, scores, **kw):  # noqa: N805
                n = input_ids.shape[1]
                if stamps["first"] is None:
                    stamps["first"] = time.perf_counter()
                if task.on_partial and n % 3 == 0:
                    try:
                        task.on_partial(tok.decode(input_ids[0], skip_special_tokens=True))
                    except Exception:  # noqa: BLE001
                        pass
                stop = task.cancel.is_set()
                if not stop and n >= 8:
                    m = _DRIFT.search(tok.decode(input_ids[0, -12:], skip_special_tokens=True))
                    stop = bool(m)
                return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)

        # FastViTHD is convolutional (conditional positional encodings) so it accepts other square sizes;
        # visual tokens = (size / 64)^2. Smaller input trades detail for much lower CPU latency.
        size = task.image_size or self.cfg.image_size or self._native_size
        size = max(256, int(size) // 64 * 64)
        proc.crop_size = {"height": size, "width": size}
        proc.size = {"shortest_edge": size}
        pixel = process_images([img], proc, model.config)[0].unsqueeze(0).to(device=model.device, dtype=self._dtype)
        with torch.inference_mode():
            out = model.generate(
                ids,
                images=pixel,
                image_sizes=[img.size],
                do_sample=False,
                num_beams=1,
                max_new_tokens=task.max_new_tokens,
                use_cache=True,
                repetition_penalty=self.cfg.repetition_penalty,
                stopping_criteria=StoppingCriteriaList([Watch()]),
            )
        t1 = time.perf_counter()
        new_tokens = int(out.shape[1])
        text = tok.batch_decode(out, skip_special_tokens=True)[0]
        text, truncated = _tidy(text, hit_limit=new_tokens >= task.max_new_tokens and not task.cancel.is_set())
        enc = self._timing
        encoder_ms = (enc["enc_end"] - enc["enc_start"]) * 1000 if "enc_end" in enc else 0.0
        first = stamps["first"] or t1
        decode_s = max(t1 - first, 1e-6)
        return Result(
            text=text,
            cancelled=task.cancel.is_set(),
            truncated=truncated,
            inference_ms=(t1 - t0) * 1000,
            encoder_ms=encoder_ms,
            ttft_ms=(first - t0) * 1000,
            new_tokens=new_tokens,
            tokens_per_s=(new_tokens - 1) / decode_s if new_tokens > 1 else 0.0,
            visual_tokens=int(enc.get("visual_tokens", 0)),
        )
