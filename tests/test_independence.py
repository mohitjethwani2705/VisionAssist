"""Section 6 of the spec: audio and video pipelines must not block each other."""
import time

import numpy as np

from app.assist.audio import FileAudioSource
from app.assist.config import LiveSettings
from app.assist.engine import AssistEngine
from app.assist.events import EventBus
from app.assist.hub import ModelHub
from app.assist.speech import SpeechManager
from tests.fakes import FakeASR, FakeCamera, FakeDetector, FakeEngine, FakePlayer, FakeTagger, FakeVLMService, tone


def make_engine(tmp_path, signal, vlm_delay=4.0, speed=1.0):
    s = LiveSettings(models_dir=tmp_path, detect_interval=0.2, scene_min_interval=0.5, scene_max_interval=5,
                     change_threshold=0.05, ocr_interval=999, sed_window=1.0, sed_hop=0.5, auto_ocr=False)
    hub = ModelHub()
    tagger, det, asr = FakeTagger(delay=0.02), FakeDetector(), FakeASR()
    hub.add("detector", lambda: det)
    hub.add("sed", lambda: tagger)
    hub.add("asr", lambda: asr)
    hub.add("ocr", lambda: (_ for _ in ()).throw(RuntimeError("no ocr in test")))
    bus = EventBus()
    events = []
    bus.sync_listeners.append(events.append)
    sm = SpeechManager([FakeEngine(seconds_per_char=0.002)], FakePlayer(), publish=bus.publish)
    vlm = FakeVLMService(delay=vlm_delay)
    eng = AssistEngine(vlm, None, s, bus=bus, hub=hub, camera_factory=lambda: FakeCamera(),
                       audio_factory=lambda ring: FileAudioSource(ring, samples=signal, speed=speed, tail_silence=0),
                       speech=sm)
    return eng, events, tagger, vlm


def test_audio_alert_arrives_while_fastvlm_is_busy(tmp_path):
    sr = 16000
    signal = np.concatenate([np.zeros(sr * 2), tone(1.5, 0.5), np.zeros(int(sr * 2.5))])   # 6 s, siren at 2.0-3.5 s
    eng, events, tagger, vlm = make_engine(tmp_path, signal, vlm_delay=5.0)
    eng.start("vi", "en")
    t0 = time.monotonic()
    time.sleep(7.0)
    status = eng.status()
    eng.stop(announce=False)

    scene_starts = [e for e in events if e["type"] == "scene"]
    alerts = [e for e in events if e["type"] == "alert" and e["key"] == "sound:siren"]
    assert alerts, "siren alert must be raised even though FastVLM was busy"
    # The siren ended at 3.5 s of audio; the first FastVLM call (5 s) was still running then.
    first_alert_wall = alerts[0]["ts"]
    assert vlm.calls, "vision pipeline ran"
    assert not scene_starts or scene_starts[0]["ts"] > first_alert_wall
    # audio continuity: every sample fed was buffered, and SED analysed ~ every window
    assert status["pipelines"]["audio_samples"] >= len(signal) - sr // 2
    assert tagger.windows >= (6 * sr - sr) / (sr / 2) * 0.8
    # video kept capturing and detecting while FastVLM was busy
    assert status["pipelines"]["frames_analysed"] >= 15
    # the alert was spoken in VI mode with critical priority
    assert any(e["type"] == "speak" and e["priority"] == 1 for e in events)


def test_slow_audio_model_does_not_stall_video(tmp_path):
    sr = 16000
    signal = np.zeros(sr * 4, np.float32)
    eng, events, tagger, vlm = make_engine(tmp_path, signal, vlm_delay=0.3)
    tagger.delay = 0.8                                  # audio model far slower than real time
    eng.start("vi", "en")
    time.sleep(4.0)
    st = eng.status()
    eng.stop(announce=False)
    assert st["pipelines"]["frames_analysed"] >= 12     # ~5/s detection continued
    assert any(e["type"] == "detections" for e in events)
    assert st["pipelines"]["sed_backlog_windows"] >= 0  # backlog is visible, not dropped


def test_deaf_mode_captions_and_visual_alerts_no_speech(tmp_path):
    sr = 16000
    signal = np.concatenate([np.zeros(sr), tone(1.2, 0.35), np.zeros(sr * 2)])
    eng, events, tagger, vlm = make_engine(tmp_path, signal)
    eng.start("deaf", "hi")
    time.sleep(4.5)
    eng.stop(announce=False)
    assert any(e["type"] == "caption" and e["text"] == "please come here" for e in events)
    al = [e for e in events if e["type"] == "alert"]
    assert al and al[0]["banner_text"] == "आपातकाल: सायरन सुनाई दिया"
    assert not any(e["type"] == "speak" for e in events)     # deaf mode: visual only
    assert not vlm.calls                                     # camera pipeline not started in deaf mode


def test_vqa_preempts_scene_and_is_grounded(tmp_path):
    sr = 16000
    eng, events, tagger, vlm = make_engine(tmp_path, np.zeros(sr * 8, np.float32), vlm_delay=3.0)
    eng.start("vi", "en")
    time.sleep(1.0)                                          # a scene description is now running
    eng.ask("Is there a chair near me?")
    time.sleep(4.5)
    eng.stop(announce=False)
    vqa = [e for e in events if e["type"] == "vqa"]
    assert vqa and "chair" in vqa[0]["answer"].lower()
    assert "chair" in vqa[0]["evidence"]["objects"]
    assert vqa[0]["end_to_end_ms"] < 4500                    # did not wait for the full scene description
