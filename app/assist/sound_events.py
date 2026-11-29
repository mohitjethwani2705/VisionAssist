"""Environmental sound-event detection with PANNs CNN14 (AudioSet, 527 classes, 16 kHz checkpoint).

Every sample is analysed: a dedicated cursor walks the ring buffer in overlapping windows (default 1.0 s window,
0.5 s hop = 50 % overlap). If inference falls behind, several pending windows are batched into one forward pass to
catch up, so the backlog shrinks instead of audio being skipped. Raw AudioSet labels are mapped to hand-written
English/Hindi descriptions (i18n.SOUND_EVENTS); speech classes are separated from non-speech events.
"""
from __future__ import annotations

import csv
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .i18n import SOUND_EVENTS, SPEECH_LABELS, SoundEvent
from .ringbuffer import AudioRingBuffer, Cursor

log = logging.getLogger("visionassist.sed")


# ----------------------------------------------------------------------------- CNN14 (Kong et al., PANNs)
def _build_cnn14(mel_w, n_fft: int, hop: int, classes: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.bn2 = nn.BatchNorm2d(cout)

        def forward(self, x, pool=(2, 2)):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool)

    class Cnn14(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("melW", torch.as_tensor(mel_w, dtype=torch.float32))   # (freq, mel)
            self.register_buffer("window", torch.hann_window(n_fft, periodic=True))
            self.bn0 = nn.BatchNorm2d(mel_w.shape[1])
            chans = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
            self.fc1 = nn.Linear(2048, 2048)
            self.fc_audioset = nn.Linear(2048, classes)

        def logmel(self, wav):                      # wav: (B, T) float32 in [-1, 1]
            spec = torch.stft(wav, n_fft, hop_length=hop, win_length=n_fft, window=self.window, center=True,
                              pad_mode="reflect", return_complex=True)
            power = spec.abs() ** 2                 # (B, freq, frames)
            mel = torch.matmul(power.transpose(1, 2), self.melW)        # (B, frames, mel)
            return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))     # ref=1.0, amin=1e-10, no top_db

        def forward(self, wav):
            x = self.logmel(wav).unsqueeze(1)       # (B, 1, frames, mel)
            x = x.transpose(1, 3)
            x = self.bn0(x)
            x = x.transpose(1, 3)
            for i in range(1, 6):
                x = getattr(self, f"conv_block{i}")(x, (2, 2))
            x = self.conv_block6(x, (1, 1))
            x = torch.mean(x, dim=3)
            x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
            x = F.relu_(self.fc1(x))
            return torch.sigmoid(self.fc_audioset(x))

    return Cnn14()


def load_labels(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return [r[2] for r in rows[1:]]


class PANNsTagger:
    sample_rate = 16000

    def __init__(self, checkpoint: Path, labels_csv: Path, device: str = "cpu"):
        import torch
        if not checkpoint.exists():
            raise FileNotFoundError(f"PANNs checkpoint missing: {checkpoint} (run scripts/download_models.py)")
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        state = state.get("model", state)
        mel_w = state["logmel_extractor.melW"].numpy()
        n_fft = 512
        self.labels = load_labels(labels_csv)
        model = _build_cnn14(mel_w, n_fft=n_fft, hop=160, classes=len(self.labels))
        keep = {k: v for k, v in state.items() if not k.startswith(("spectrogram_extractor", "logmel_extractor"))}
        missing, unexpected = model.load_state_dict(keep, strict=False)
        missing = [m for m in missing if m not in ("melW", "window")]
        if missing:
            raise RuntimeError(f"PANNs checkpoint incompatible, missing {missing[:5]}")
        self.model = model.to(device).float().eval()
        self.device = device
        self.index = {name: i for i, name in enumerate(self.labels)}
        self.speech_idx = [self.index[n] for n in SPEECH_LABELS if n in self.index]
        self.event_idx = {ev.key: [self.index[n] for n in ev.labels if n in self.index] for ev in SOUND_EVENTS}

    def predict(self, windows: np.ndarray) -> np.ndarray:
        import torch
        with torch.inference_mode():
            x = torch.as_tensor(np.atleast_2d(windows), dtype=torch.float32, device=self.device)
            return self.model(x).cpu().numpy()

    def top(self, probs: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        idx = np.argsort(-probs)[:k]
        return [(self.labels[i], round(float(probs[i]), 3)) for i in idx]


def interpret(probs: np.ndarray, tagger, scale: float = 1.0) -> tuple[list[tuple[SoundEvent, float, str]], float]:
    """Map AudioSet probabilities to our events. Returns ([(event, score, best_label)], speech_prob)."""
    hits = []
    for ev in SOUND_EVENTS:
        idx = tagger.event_idx.get(ev.key) or []
        if not idx:
            continue
        j = max(idx, key=lambda i: probs[i])
        score = float(probs[j])
        if score >= ev.threshold * scale:
            hits.append((ev, score, tagger.labels[j]))
    speech = float(max((probs[i] for i in tagger.speech_idx), default=0.0))
    hits.sort(key=lambda h: (h[0].priority, -h[1]))
    return hits, speech


class SoundEventPipeline:
    def __init__(self, ring: AudioRingBuffer, tagger_factory: Callable[[], PANNsTagger],
                 on_event: Callable[[SoundEvent, float, str, dict], None], metrics=None,
                 window: float = 1.0, hop: float = 0.5, threshold_scale: float = 1.0,
                 on_frame: Callable[[dict], None] | None = None, max_batch: int = 8):
        self.ring, self.tagger_factory, self.on_event, self.metrics = ring, tagger_factory, on_event, metrics
        self.win = int(window * ring.sr)
        self.hop = int(hop * ring.sr)
        self.scale = threshold_scale
        self.on_frame = on_frame
        self.max_batch = max_batch
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.windows_done = 0
        self.error: str | None = None
        self.next_start = 0
        self.overrun_samples = 0
        self.last_top: list = []
        self.speech_prob = 0.0

    def start(self) -> None:
        self._stop.clear()
        self.next_start = self.ring.written
        self._thread = threading.Thread(target=self._loop, name="sound-events", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def backlog_windows(self) -> int:
        avail = self.ring.written - self.next_start
        return max(0, (avail - self.win) // self.hop + 1) if avail >= self.win else 0

    def _loop(self) -> None:
        try:
            tagger = self.tagger_factory()
        except Exception as exc:  # noqa: BLE001
            self.error = f"Sound-event model unavailable: {exc}"
            log.exception("PANNs load failed")
            return
        while not self._stop.is_set():
            if not self.ring.wait_for(self.next_start + self.win, timeout=0.5):
                continue
            n = min(self.max_batch, self.backlog_windows())
            if n <= 0:
                continue
            starts = [self.next_start + i * self.hop for i in range(n)]
            oldest = self.ring.oldest()
            if starts[0] < oldest:                     # only after a >ring_seconds stall; counted, not silent
                self.overrun_samples += oldest - starts[0]
                self.next_start = oldest
                continue
            batch = np.stack([self.ring.read(s, s + self.win)[0] for s in starts])
            t0 = time.perf_counter()
            try:
                probs = tagger.predict(batch)
            except Exception as exc:  # noqa: BLE001
                log.exception("sound-event inference failed")
                self.error = str(exc)
                time.sleep(0.5)
                continue
            infer_ms = (time.perf_counter() - t0) * 1000
            self.next_start = starts[-1] + self.hop
            self.windows_done += n
            if self.metrics:
                self.metrics.latency("sed_infer_ms_per_batch", infer_ms)
                self.metrics.gauge("sed_backlog_windows", self.backlog_windows())
                self.metrics.gauge("sed_last_batch", n)
                for _ in range(n):
                    self.metrics.tick("sed_windows")
            for s, p in zip(starts, probs):
                hits, speech = interpret(p, tagger, self.scale)
                self.speech_prob = speech
                self.last_top = tagger.top(p, 5)
                arrival = self.ring.time_of(s + self.win)
                lat = (time.monotonic() - arrival) * 1000 if arrival else None
                info = {"window_start_s": round(s / self.ring.sr, 2), "window_end_s": round((s + self.win) / self.ring.sr, 2),
                        "speech_prob": round(speech, 3), "top": self.last_top, "latency_ms": round(lat) if lat else None}
                if self.on_frame:
                    self.on_frame(info)
                for ev, score, label in hits:
                    if self.metrics and lat is not None:
                        self.metrics.latency("sed_detect_latency_ms", lat)
                    self.on_event(ev, score, label, info)
