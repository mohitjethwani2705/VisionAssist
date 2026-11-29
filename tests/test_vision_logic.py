import numpy as np

from app.assist import detector as d
from app.assist.video import FrameSampler, LatestFrame, change_score
from app.assist.vlm import TemplateFallback, similar


def dets():
    return [d.make_detection("person", 0.9, 280, 50, 360, 470, 640, 480),
            d.make_detection("Person", 0.8, 300, 60, 340, 400, 640, 480),
            d.make_detection("Chair", 0.7, 10, 200, 150, 400, 640, 480),
            d.make_detection("Dining table", 0.6, 500, 250, 630, 420, 640, 480),
            d.make_detection("Human face", 0.9, 300, 60, 330, 90, 640, 480)]


def test_positions_aliases_and_filtering():
    ds = [x for x in dets() if x]
    assert len(ds) == 4                                   # body parts dropped
    assert {(x.name, x.pos) for x in ds} == {("person", "ahead"), ("chair", "left"), ("table", "right")}


def test_english_and_hindi_descriptions():
    ds = [x for x in dets() if x]
    en = d.describe(ds, "en")
    assert en.startswith("Two people are in front of you.")
    assert "A chair is on your left." in en and "A table is on your right." in en
    hi = d.describe(ds, "hi")
    assert "आपके सामने दो व्यक्ति हैं।" in hi and "आपकी बाईं ओर एक कुर्सी है।" in hi


def test_hazard_rule_is_conservative():
    car_far = d.make_detection("car", 0.9, 300, 200, 340, 230, 640, 480)
    car_big = d.make_detection("car", 0.9, 150, 100, 500, 470, 640, 480)
    chair_left = d.make_detection("chair", 0.9, 0, 100, 200, 479, 640, 480)
    assert d.hazards([car_far, chair_left]) == []
    hz = d.hazards([car_big])
    assert hz and hz[0][0] == "vehicle"
    assert "may be close" in d.hazard_phrase("vehicle", car_big, "en")   # wording avoids a distance claim
    assert "metre" not in d.hazard_phrase("vehicle", car_big, "en")


def test_frame_sampler_skips_unchanged_scene():
    s = FrameSampler(detect_interval=1.0, scene_min=5, scene_max=30, change_threshold=0.1)
    g = np.zeros((48, 64), np.float32)
    assert s.should_detect(0.0) and not s.should_detect(0.5) and s.should_detect(1.0)
    ok, why, _ = s.scene_decision(0.0, g, frozenset())
    assert ok and why == "first"
    s.mark_scene(0.0, g, frozenset())
    assert s.scene_decision(3.0, g, frozenset())[1] == "min-interval"
    assert s.scene_decision(10.0, g, frozenset())[:2] == (False, "unchanged")
    assert s.scene_decision(100.0, g, frozenset())[:2] == (False, "unchanged")      # never re-describe a static scene
    g2 = np.ones((48, 64), np.float32)
    assert s.scene_decision(10.0, g2, frozenset())[:2] == (True, "visual-change")
    assert s.scene_decision(10.0, g, frozenset({("door", "left", 1)}))[:2] == (True, "objects-changed")


def test_change_score_range():
    a = np.zeros((48, 64), np.float32)
    assert change_score(a, a) == 0.0
    assert change_score(None, a) == 1.0
    assert 0.9 <= change_score(a, np.ones_like(a)) <= 1.0


def test_latest_frame_drops_oldest():
    slot = LatestFrame()
    for i in range(5):
        slot.put(i)
    fid, frame, _ = slot.get()
    assert frame == 4 and fid == 5 and slot.dropped == 4


def test_template_fallback_is_grounded():
    ds = [x for x in dets() if x]
    fb = TemplateFallback()
    assert "chair" in fb.answer("Is there a chair near me?", ds).lower()
    assert fb.answer("Is there anyone in front of me?", ds).startswith("Yes, 2 people")
    assert "cannot see" in fb.answer("Where is my rod?", ds)
    assert fb.answer("What is written on this board?", ds, "EXIT") == "The text says: EXIT."
    assert similar("a chair on the left", "a chair on the left") == 1.0
