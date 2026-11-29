import time

import numpy as np

from app.assist.asr import EnergyVAD, SpeechPipeline
from app.assist.audio import FileAudioSource
from app.assist.ringbuffer import AudioRingBuffer
from app.assist.sound_events import SoundEventPipeline
from tests.fakes import FakeASR, FakeTagger, tone


def test_vad_finds_two_utterances():
    sr = 16000
    x = np.concatenate([np.zeros(sr), tone(1.0, 0.3), np.zeros(sr), tone(0.8, 0.3), np.zeros(sr)])
    x += np.random.default_rng(0).normal(0, 0.002, len(x)).astype(np.float32)
    vad = EnergyVAD(sr)
    segs = []
    for i in range(0, len(x) - vad.frame + 1, vad.frame):
        segs += vad.process(x[i:i + vad.frame], i)
    assert len(segs) == 2
    (s1, e1), (s2, e2) = segs
    assert 0.6 * sr <= s1 <= 1.05 * sr and e1 >= 2.0 * sr
    assert 2.6 * sr <= s2 <= 3.05 * sr


def test_sound_events_every_window_processed_even_with_slow_model():
    """Model slower than real time per window -> batching catches up; no window is skipped."""
    ring = AudioRingBuffer(16000, 60)
    sig = np.concatenate([np.zeros(16000 * 2), tone(1.5, 0.5), np.zeros(16000 * 2)])
    tagger = FakeTagger(delay=0.12)                    # 0.12 s per window, hop is 0.1 s at speed 1 (window 0.2s)
    hits = []
    sed = SoundEventPipeline(ring, lambda: tagger, lambda ev, s, l, info: hits.append((ev.key, info["window_start_s"])),
                             window=0.2, hop=0.1)
    sed.start()
    src = FileAudioSource(ring, samples=sig, speed=1.0, tail_silence=0)
    src.start()
    assert src.finished.wait(10)
    time.sleep(1.5)
    sed.stop()
    expected = (len(sig) - int(0.2 * 16000)) // int(0.1 * 16000) + 1
    assert ring.written == len(sig)                  # every captured sample reached the buffer
    assert sed.windows_done >= expected - 1          # every window analysed (catch-up by batching)
    assert sed.overrun_samples == 0
    assert any(k == "siren" for k, _ in hits)
    assert all(1.7 <= t <= 3.6 for _, t in hits)


def test_speech_pipeline_captions_and_question_priority():
    ring = AudioRingBuffer(16000, 60)
    caps = []
    asr = FakeASR(delay=0.05)
    sp = SpeechPipeline(ring, lambda: asr, caps.append)
    sp.continuous = True
    sp.start()
    sig = np.concatenate([np.zeros(8000), tone(1.0, 0.3), np.zeros(16000)])
    src = FileAudioSource(ring, samples=sig, speed=4.0)
    src.start()
    assert src.finished.wait(5)
    time.sleep(1.0)
    assert caps and caps[0]["text"] == "please come here" and caps[0]["kind"] == "caption"
    got = []
    sp.submit_question(0, ring.written, got.append)
    time.sleep(0.5)
    assert got and got[0]["kind"] == "question"
    sp.stop()
