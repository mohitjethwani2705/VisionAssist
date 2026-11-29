from app.assist.alerts import Alert, AlertManager
from app.assist.i18n import CRITICAL, HAZARD


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def mk(key, prio=HAZARD, conf=0.9):
    return Alert(key=key, priority=prio, source="audio", banner={"en": "X"}, text={"en": "x"}, spoken={"en": "x"},
                 confidence=conf)


def test_cooldown_and_dedup():
    c = Clock()
    m = AlertManager(clock=c)
    assert m.raise_alert(mk("sound:horn"), cooldown=5)
    c.t += 2
    assert not m.raise_alert(mk("sound:horn"), cooldown=5)     # duplicate inside cooldown
    assert m.history[-1].count == 2                             # folded into the visible entry
    c.t += 4
    assert m.raise_alert(mk("sound:horn"), cooldown=5)          # after cooldown: new alert
    assert m.suppressed == 1


def test_different_events_not_suppressed_and_confidence_threshold():
    m = AlertManager(clock=Clock())
    assert m.raise_alert(mk("sound:horn"))
    assert m.raise_alert(mk("sound:siren", CRITICAL))
    assert not m.raise_alert(mk("sound:dog", conf=0.1), min_confidence=0.3)
    assert [a.key for a in m.recent()] == ["sound:horn", "sound:siren"]


def test_listener_called_and_as_dict_language():
    m = AlertManager(clock=Clock())
    seen = []
    m.listeners.append(seen.append)
    a = Alert("k", CRITICAL, "audio", {"en": "SIREN", "hi": "सायरन"}, {"en": "a siren", "hi": "सायरन बज रहा"}, {})
    m.raise_alert(a)
    assert seen and seen[0].as_dict("hi")["banner_text"] == "सायरन"
    assert seen[0].as_dict("en")["priority_name"] == "critical"
