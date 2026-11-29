"""Local text-to-speech for VisionAssist.

The browser's Web Speech API refuses to speak without a fresh user gesture on some Chrome/Edge builds, and a
description arrives 25-50 s after the click. So the server can synthesise speech itself and the page plays the
WAV through one <audio> element that was unlocked during the Analyze click.

  * Windows : System.Speech (SAPI) through one long-lived PowerShell worker (app/tts_worker.ps1)
  * Linux   : espeak-ng / espeak if installed
  * otherwise: unavailable -> /api/tts answers 501 and the page falls back to the browser's own voice.
Everything stays on this computer.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

log = logging.getLogger("visionassist.tts")
WORKER = Path(__file__).with_name("tts_worker.ps1")
MAX_CHARS = 700


class TTSUnavailable(RuntimeError):
    pass


class TTSNoVoice(TTSUnavailable):
    """The engine works but has no English voice installed."""


class TTSService:
    def __init__(self) -> None:
        self.engine: str | None = None          # "sapi" | "espeak-ng" | "espeak" | None
        self._exe: str | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._cache: "OrderedDict[tuple, bytes]" = OrderedDict()
        self._voices: dict[str, list[str]] | None = None
        self.last_error: str | None = None
        self._detect()

    # ------------------------------------------------------------------ detection
    def _detect(self) -> None:
        if sys.platform == "win32":
            ps = shutil.which("powershell") or shutil.which("pwsh")
            if ps and WORKER.exists():
                self.engine, self._exe = "sapi", ps
        else:
            for name in ("espeak-ng", "espeak"):
                exe = shutil.which(name)
                if exe:
                    self.engine, self._exe = name, exe
                    break
        log.info("TTS engine: %s", self.engine or "none (the browser voice will be used)")

    @property
    def available(self) -> bool:
        return self.engine is not None

    def warm_up(self) -> None:
        """Start the worker early so the first sentence is not slow."""
        if not self.engine:
            return
        try:
            if self.engine == "sapi":
                with self._lock:
                    self._ensure_worker()
            self.voices()
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            log.warning("TTS warm-up failed: %s", exc)

    # ------------------------------------------------------------------ SAPI worker
    def _ensure_worker(self) -> None:
        if self._proc and self._proc.poll() is None:
            return
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._lines = queue.Queue()
        self._proc = subprocess.Popen(
            [self._exe, "-NoProfile", "-NoLogo", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags,
        )
        q, out = self._lines, self._proc.stdout

        def reader() -> None:
            try:
                for line in out:
                    q.put(line.rstrip("\r\n"))
            finally:
                q.put(None)

        threading.Thread(target=reader, daemon=True, name="tts-reader").start()
        first = self._read(30)
        if first != "READY":
            self._kill()
            raise TTSUnavailable(f"speech worker did not start ({first})")

    def _read(self, timeout: float) -> str | None:
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self._kill()
                raise TTSUnavailable("speech worker timed out") from None
            if line is None:
                return "EOF"
            if line.strip():
                return line

    def _kill(self) -> None:
        p, self._proc = self._proc, None
        if p and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass

    def _ask(self, req: dict, timeout: float) -> str:
        for attempt in (1, 2):
            try:
                self._ensure_worker()
                assert self._proc and self._proc.stdin
                self._proc.stdin.write(json.dumps(req, ensure_ascii=True) + "\n")   # ASCII only: no code-page surprises
                self._proc.stdin.flush()
                return self._read(timeout) or "EOF"
            except (OSError, TTSUnavailable) as exc:
                self._kill()
                if attempt == 2:
                    raise TTSUnavailable(str(exc)) from exc
        raise TTSUnavailable("unreachable")

    # ------------------------------------------------------------------ public
    def voices(self, lang: str = "en") -> list[str]:
        """Installed voices for a language prefix (en-*, hi-*)."""
        if self._voices is None:
            self._voices = {}
        if lang in self._voices:
            return self._voices[lang]
        names: list[str] = []
        if self.engine == "sapi":
            try:
                with self._lock:
                    reply = self._ask({"cmd": "voices", "lang": lang}, 20)
                if reply.startswith("VOICES "):
                    names = [str(n) for n in json.loads(reply[7:])]
            except Exception as exc:  # noqa: BLE001
                log.warning("could not list voices: %s", exc)
                return names
        elif self.engine:
            names = [lang]
        self._voices[lang] = names
        return names

    def synthesize(self, text: str, voice: str = "", lang: str = "en", rate: float = 1.0) -> bytes:
        text = " ".join(text.split())
        if not self.engine:
            raise TTSUnavailable("no local speech engine is installed")
        key = (self.engine, voice, text, lang, round(rate, 2))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        out = Path(tempfile.gettempdir()) / f"va-tts-{uuid.uuid4().hex}.wav"
        try:
            if self.engine == "sapi":
                with self._lock:                       # one sentence at a time through the worker
                    reply = self._ask({"cmd": "speak", "text": text, "voice": voice, "out": str(out), "lang": lang,
                                       "rate": int(max(-10, min(10, round((rate - 1.0) * 10))))}, 60)
                if reply.startswith("NOVOICE"):
                    raise TTSNoVoice(f"No Windows voice is installed for language '{lang}'.")
                if reply != "OK":
                    raise TTSUnavailable(reply[4:] if reply.startswith("ERR ") else reply)
            else:
                cmd = [self._exe, "-s", str(int(165 * rate)), "-v", lang, "-w", str(out)]
                subprocess.run(cmd + ["--", text], check=True, capture_output=True, timeout=60)
            data = out.read_bytes()
        except subprocess.SubprocessError as exc:
            raise TTSUnavailable(f"{self.engine} failed: {exc}") from exc
        finally:
            out.unlink(missing_ok=True)
        if len(data) < 64 or data[:4] != b"RIFF":
            raise TTSUnavailable("the speech engine produced no audio")
        self._cache[key] = data
        while len(self._cache) > 48:
            self._cache.popitem(last=False)
        return data

    def close(self) -> None:
        self._kill()
