from app.assist.i18n import SOUND_EVENTS, CRITICAL, HAZARD, plural
from app.assist.ocr import clean_lines, script_language


def test_every_sound_event_has_both_languages_and_natural_text():
    keys = set()
    for ev in SOUND_EVENTS:
        assert ev.key not in keys
        keys.add(ev.key)
        for field in (ev.banner, ev.text):
            assert field.get("en") and field.get("hi")
        assert ev.text["en"].endswith(".")                 # a sentence, not a raw label
    assert {"siren", "fire_alarm", "horn", "doorbell", "glass_break", "baby_cry", "dog", "phone", "knock"} <= keys
    pr = {e.key: e.priority for e in SOUND_EVENTS}
    assert pr["siren"] == CRITICAL and pr["fire_alarm"] == CRITICAL and pr["horn"] == HAZARD


def test_script_language_and_ocr_cleanup():
    assert script_language("EXIT") == "en"
    assert script_language("बाहर निकलें") == "hi"
    assert script_language("123") == "unknown"
    res = [([[0, 50], [100, 50], [100, 70], [0, 70]], "Entrance", 0.9),
           ([[0, 0], [100, 0], [100, 20], [0, 20]], "Main", 0.95),
           ([[0, 100], [10, 100], [10, 110], [0, 110]], "x", 0.99),
           ([[0, 130], [100, 130], [100, 150], [0, 150]], "noise", 0.1)]
    lines = clean_lines(res)
    assert [l["text"] for l in lines] == ["Main", "Entrance"]


def test_plurals():
    assert plural("person", 2) == "people" and plural("bus", 3) == "buses" and plural("chair", 2) == "chairs"
