import threading

import numpy as np

from app.assist.ringbuffer import AudioRingBuffer, Cursor


def test_every_sample_read_exactly_once_across_wraparound():
    ring = AudioRingBuffer(sample_rate=1000, seconds=1.0)      # capacity 1000
    cur = Cursor(ring, "t", start=0)
    data = np.arange(5000, dtype=np.float32)
    got = []
    for i in range(0, 5000, 300):                                # writes of 300, reads of 250 -> wraps many times
        ring.write(data[i:i + 300])
        while cur.backlog() >= 250:
            got.append(cur.take(250, timeout=0.1))
    got.append(cur.take_available())
    out = np.concatenate(got)
    assert np.array_equal(out, data)
    assert cur.overrun_samples == 0


def test_overrun_is_counted_never_silent():
    ring = AudioRingBuffer(sample_rate=100, seconds=1.0)        # capacity 100
    cur = Cursor(ring, "slow", start=0)
    ring.write(np.ones(250, np.float32))
    x = cur.take(50, timeout=0.1)
    assert cur.overrun_samples == 150                            # the consumer learns exactly how much it lost
    assert len(x) == 50


def test_overlapping_windows_cover_stream():
    ring = AudioRingBuffer(sample_rate=1000, seconds=10)
    ring.write(np.arange(3000, dtype=np.float32))
    win, hop = 1000, 500
    starts = list(range(0, 3000 - win + 1, hop))
    covered = np.zeros(3000, bool)
    for s in starts:
        w, lost = ring.read(s, s + win)
        assert lost == 0 and len(w) == win and w[0] == s
        covered[s:s + win] = True
    assert covered.all()


def test_concurrent_writer_and_two_independent_consumers():
    ring = AudioRingBuffer(sample_rate=16000, seconds=5)
    a, b = Cursor(ring, "a", start=0), Cursor(ring, "b", start=0)
    total = 16000 * 3
    sums = {"a": 0.0, "b": 0.0}

    def consume(c, key, n):
        got = 0
        while got < total:
            x = c.take(min(n, total - got), timeout=1)
            if x is None:
                continue
            got += len(x)
            sums[key] += float(x.sum())

    ta = threading.Thread(target=consume, args=(a, "a", 480))
    tb = threading.Thread(target=consume, args=(b, "b", 8000))
    ta.start(); tb.start()
    for i in range(0, total, 1600):
        ring.write(np.ones(1600, np.float32))
    ta.join(5); tb.join(5)
    assert sums["a"] == sums["b"] == total
    assert a.overrun_samples == b.overrun_samples == 0
