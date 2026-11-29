import time

from app.assist.i18n import CRITICAL, IMPORTANT, SCENE
from app.assist.speech import SpeechManager
from tests.fakes import FakeEngine, FakePlayer


def wait(pred, t=5.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_no_overlap_and_alert_interrupts_scene():
    eng, player = FakeEngine(seconds_per_char=0.02), FakePlayer()
    sm = SpeechManager([eng], player)
    sm.say("A long scene description that takes a while to read out loud.", "en", SCENE, "scene")
    assert wait(lambda: sm.is_speaking)
    sm.say("Warning! A vehicle horn is sounding nearby.", "en", CRITICAL, "alert")
    assert wait(lambda: sm.interrupted == 1)
    assert wait(lambda: len(eng.texts) == 2)
    assert eng.texts[1][0].startswith("Warning!")


def test_only_newest_scene_waits_and_repeat():
    eng, player = FakeEngine(seconds_per_char=0.01), FakePlayer()
    sm = SpeechManager([eng], player)
    sm.say("Answer to your question.", "en", IMPORTANT, "response")
    assert wait(lambda: sm.is_speaking)
    sm.say("scene one", "en", SCENE, "scene")
    sm.say("scene two", "en", SCENE, "scene")
    assert wait(lambda: not sm.is_speaking and not sm._heap, 5)
    spoken = [t for t, _ in eng.texts]
    assert "scene one" not in spoken and "scene two" in spoken
    assert sm.repeat()
    assert wait(lambda: eng.texts[-1][0] == "scene two" and len(eng.texts) == 3)


def test_hindi_routes_to_browser_when_no_server_voice():
    events = []
    sm = SpeechManager([FakeEngine(langs=("en",))], FakePlayer(), publish=lambda k, /, **kw: events.append((k, kw)))
    sm.say("नमस्ते", "hi", IMPORTANT, "response")
    assert wait(lambda: any(k == "speak" and kw["engine"] == "browser" and kw["lang"] == "hi" for k, kw in events))
