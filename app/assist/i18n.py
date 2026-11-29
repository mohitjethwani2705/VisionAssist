"""Hand-written English / Hindi phrases (no mechanical translation of model class names)."""
from __future__ import annotations

from dataclasses import dataclass, field

LANGS = ("en", "hi")

# --------------------------------------------------------------------------- priorities
CRITICAL, HAZARD, IMPORTANT, SCENE, CAPTION = 1, 2, 3, 4, 5
PRIORITY_NAMES = {CRITICAL: "critical", HAZARD: "hazard", IMPORTANT: "important", SCENE: "scene", CAPTION: "caption"}


@dataclass(frozen=True)
class SoundEvent:
    key: str
    priority: int
    labels: tuple[str, ...]           # AudioSet display names that map to this event
    threshold: float                  # probability needed (max over labels)
    icon: str
    banner: dict                      # big visual alert text, per language
    text: dict                        # natural description, per language
    spoken: dict = field(default_factory=dict)   # VI-mode warning (defaults to text)
    cooldown: float = 8.0


SOUND_EVENTS: tuple[SoundEvent, ...] = (
    SoundEvent("siren", CRITICAL,
               ("Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
                "Fire engine, fire truck (siren)", "Emergency vehicle"), 0.20, "🚨",
               {"en": "EMERGENCY: SIREN DETECTED", "hi": "आपातकाल: सायरन सुनाई दिया"},
               {"en": "An emergency vehicle siren is audible nearby.", "hi": "पास में आपातकालीन वाहन का सायरन सुनाई दे रहा है।"},
               {"en": "Warning! An emergency siren is audible nearby.", "hi": "सावधान! पास में आपातकालीन सायरन सुनाई दे रहा है।"}),
    SoundEvent("fire_alarm", CRITICAL,
               ("Fire alarm", "Smoke detector, smoke alarm"), 0.18, "🔥",
               {"en": "WARNING: FIRE ALARM DETECTED", "hi": "चेतावनी: फ़ायर अलार्म बज रहा है"},
               {"en": "A fire or smoke alarm is sounding.", "hi": "आग या धुएँ का अलार्म बज रहा है।"},
               {"en": "Warning! A fire alarm is sounding.", "hi": "सावधान! फ़ायर अलार्म बज रहा है।"}),
    SoundEvent("glass_break", CRITICAL,
               ("Shatter", "Glass", "Breaking"), 0.30, "💥",
               {"en": "GLASS BREAKING SOUND DETECTED", "hi": "काँच टूटने की आवाज़"},
               {"en": "A sound like breaking glass was heard.", "hi": "काँच टूटने जैसी आवाज़ सुनाई दी।"},
               {"en": "Warning! A sound like breaking glass was heard.", "hi": "सावधान! काँच टूटने जैसी आवाज़ सुनाई दी।"}),
    SoundEvent("scream", CRITICAL,
               ("Screaming", "Yell", "Shout", "Battle cry"), 0.35, "📢",
               {"en": "SHOUTING / SCREAMING DETECTED", "hi": "चीखने-चिल्लाने की आवाज़"},
               {"en": "Someone is shouting or screaming nearby.", "hi": "पास में कोई चिल्ला रहा है।"},
               {"en": "Attention! Someone is shouting nearby.", "hi": "ध्यान दें! पास में कोई चिल्ला रहा है।"}),
    SoundEvent("alarm", CRITICAL,
               ("Alarm", "Buzzer", "Alarm clock", "Reversing beeps"), 0.30, "⏰",
               {"en": "ALARM SOUNDING", "hi": "अलार्म बज रहा है"},
               {"en": "An alarm or warning buzzer is sounding.", "hi": "कोई अलार्म या चेतावनी बज़र बज रहा है।"},
               {"en": "Warning! An alarm is sounding.", "hi": "सावधान! एक अलार्म बज रहा है।"}),
    SoundEvent("horn", HAZARD,
               ("Vehicle horn, car horn, honking", "Air horn, truck horn", "Toot", "Car alarm"), 0.18, "📯",
               {"en": "WARNING: VEHICLE HORN DETECTED", "hi": "चेतावनी: वाहन का हॉर्न"},
               {"en": "A vehicle horn is sounding nearby.", "hi": "पास में किसी वाहन का हॉर्न बज रहा है।"},
               {"en": "Warning! A vehicle horn is sounding nearby.", "hi": "सावधान! पास में वाहन का हॉर्न बज रहा है।"},
               cooldown=5.0),
    SoundEvent("vehicle", HAZARD,
               ("Car passing by", "Motorcycle", "Truck", "Bus", "Accelerating, revving, vroom", "Train", "Train horn"),
               0.50, "🚗",
               {"en": "VEHICLE SOUND NEARBY", "hi": "पास में वाहन की आवाज़"},
               {"en": "A vehicle can be heard nearby.", "hi": "पास में किसी वाहन की आवाज़ सुनाई दे रही है।"},
               {"en": "Caution, a vehicle can be heard nearby.", "hi": "सावधान, पास में वाहन की आवाज़ है।"},
               cooldown=20.0),
    SoundEvent("construction", HAZARD,
               ("Jackhammer", "Drill", "Power tool", "Sawing", "Hammer"), 0.40, "🚧",
               {"en": "CONSTRUCTION / MACHINE NOISE", "hi": "निर्माण या मशीन की आवाज़"},
               {"en": "Construction or machine noise is nearby.", "hi": "पास में निर्माण कार्य या मशीन की आवाज़ है।"},
               cooldown=30.0),
    SoundEvent("doorbell", IMPORTANT,
               ("Doorbell", "Ding-dong"), 0.20, "🔔",
               {"en": "DOORBELL RINGING", "hi": "दरवाज़े की घंटी बज रही है"},
               {"en": "Someone is ringing the doorbell.", "hi": "दरवाज़े की घंटी बज रही है।"}),
    SoundEvent("knock", IMPORTANT,
               ("Knock",), 0.30, "🚪",
               {"en": "KNOCKING AT THE DOOR", "hi": "दरवाज़े पर दस्तक"},
               {"en": "Someone is knocking.", "hi": "कोई दरवाज़ा खटखटा रहा है।"}),
    SoundEvent("baby_cry", IMPORTANT,
               ("Baby cry, infant cry", "Crying, sobbing"), 0.25, "👶",
               {"en": "BABY CRYING", "hi": "बच्चा रो रहा है"},
               {"en": "A baby is crying.", "hi": "एक बच्चा रो रहा है।"}),
    SoundEvent("phone", IMPORTANT,
               ("Telephone bell ringing", "Ringtone", "Telephone"), 0.30, "📱",
               {"en": "PHONE RINGING", "hi": "फ़ोन बज रहा है"},
               {"en": "A phone is ringing.", "hi": "फ़ोन बज रहा है।"}),
    SoundEvent("dog", IMPORTANT,
               ("Bark", "Dog", "Growling", "Bow-wow"), 0.35, "🐕",
               {"en": "DOG BARKING", "hi": "कुत्ता भौंक रहा है"},
               {"en": "A dog is barking nearby.", "hi": "पास में एक कुत्ता भौंक रहा है।"}, cooldown=20.0),
    SoundEvent("appliance", IMPORTANT,
               ("Beep, bleep", "Microwave oven", "Whistle", "Ding"), 0.35, "🔊",
               {"en": "APPLIANCE ALERT / BEEPING", "hi": "उपकरण की बीप"},
               {"en": "An appliance is beeping or signalling.", "hi": "कोई उपकरण बीप कर रहा है।"}, cooldown=15.0),
    SoundEvent("crowd", IMPORTANT,
               ("Crowd", "Hubbub, speech noise, speech babble", "Cheering", "Applause"), 0.45, "👥",
               {"en": "CROWD NOISE", "hi": "भीड़ का शोर"},
               {"en": "There is crowd noise around you.", "hi": "आसपास भीड़ का शोर है।"}, cooldown=60.0),
)

SPEECH_LABELS = ("Speech", "Male speech, man speaking", "Female speech, woman speaking",
                 "Child speech, kid speaking", "Conversation", "Narration, monologue")

# --------------------------------------------------------------------------- objects
OBJECT_HI = {
    "person": "व्यक्ति", "man": "आदमी", "woman": "महिला", "boy": "लड़का", "girl": "लड़की", "child": "बच्चा",
    "chair": "कुर्सी", "table": "मेज़", "dining table": "मेज़", "desk": "डेस्क", "door": "दरवाज़ा",
    "window": "खिड़की", "mobile phone": "मोबाइल फ़ोन", "cell phone": "मोबाइल फ़ोन", "telephone": "फ़ोन",
    "bag": "बैग", "handbag": "हैंडबैग", "backpack": "बैकपैक", "suitcase": "सूटकेस", "bottle": "बोतल",
    "car": "कार", "bus": "बस", "truck": "ट्रक", "motorcycle": "मोटरसाइकिल", "bicycle": "साइकिल",
    "vehicle": "वाहन", "van": "वैन", "taxi": "टैक्सी", "train": "ट्रेन", "stairs": "सीढ़ियाँ",
    "traffic light": "ट्रैफ़िक सिग्नल", "traffic sign": "यातायात चिह्न", "stop sign": "स्टॉप साइन",
    "dog": "कुत्ता", "cat": "बिल्ली", "cup": "कप", "mug": "मग", "laptop": "लैपटॉप", "computer monitor": "मॉनिटर",
    "tv": "टीवी", "television": "टीवी", "couch": "सोफ़ा", "sofa bed": "सोफ़ा", "bed": "बिस्तर", "book": "किताब",
    "clock": "घड़ी", "sink": "सिंक", "refrigerator": "फ़्रिज", "oven": "ओवन", "microwave oven": "माइक्रोवेव",
    "potted plant": "गमले का पौधा", "houseplant": "पौधा", "plant": "पौधा", "tree": "पेड़", "bench": "बेंच",
    "umbrella": "छाता", "keyboard": "कीबोर्ड", "computer keyboard": "कीबोर्ड", "mouse": "माउस",
    "computer mouse": "माउस", "remote": "रिमोट", "remote control": "रिमोट", "glasses": "चश्मा",
    "building": "इमारत", "house": "मकान", "street light": "स्ट्रीट लाइट", "fire hydrant": "फ़ायर हाइड्रेंट",
    "wheelchair": "व्हीलचेयर", "shelf": "शेल्फ़", "cabinetry": "अलमारी", "cupboard": "अलमारी", "box": "डिब्बा",
    "poster": "पोस्टर", "whiteboard": "व्हाइटबोर्ड", "pen": "पेन", "knife": "चाकू", "fork": "काँटा",
    "spoon": "चम्मच", "bowl": "कटोरा", "plate": "प्लेट", "wine glass": "गिलास", "lamp": "लैंप",
    "ceiling fan": "पंखा", "fan": "पंखा", "pillow": "तकिया", "curtain": "पर्दा", "toilet": "शौचालय",
    "bathtub": "बाथटब", "mirror": "आईना", "footwear": "जूते", "clothing": "कपड़े", "rod": "छड़",
    "stick": "छड़ी", "pole": "खंभा", "obstacle": "बाधा", "kitchen appliance": "रसोई उपकरण",
    # remaining COCO / Open Images classes, so Hindi output never falls back to an English object name
    "airplane": "हवाई जहाज़", "boat": "नाव", "parking meter": "पार्किंग मीटर", "bird": "पक्षी", "horse": "घोड़ा",
    "sheep": "भेड़", "cow": "गाय", "elephant": "हाथी", "bear": "भालू", "zebra": "ज़ेबरा", "giraffe": "जिराफ़",
    "tie": "टाई", "frisbee": "फ्रिस्बी", "skis": "स्की", "snowboard": "स्नोबोर्ड", "sports ball": "गेंद",
    "kite": "पतंग", "baseball bat": "बल्ला", "baseball glove": "दस्ताना", "skateboard": "स्केटबोर्ड",
    "surfboard": "सर्फ़बोर्ड", "tennis racket": "टेनिस रैकेट", "banana": "केला", "apple": "सेब",
    "sandwich": "सैंडविच", "orange": "संतरा", "broccoli": "ब्रोकली", "carrot": "गाजर", "hot dog": "हॉट डॉग",
    "pizza": "पिज़्ज़ा", "donut": "डोनट", "cake": "केक", "microwave": "माइक्रोवेव", "toaster": "टोस्टर",
    "vase": "फूलदान", "scissors": "कैंची", "teddy bear": "टेडी बियर", "hair drier": "हेयर ड्रायर",
    "toothbrush": "टूथब्रश", "ladder": "सीढ़ी (लैडर)", "cabinet": "अलमारी",
}

# classes treated as moving hazards / obstacles by the visual hazard rule
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle", "vehicle", "van", "taxi", "train",
                   "land vehicle", "ambulance", "limousine", "golf cart", "auto rickshaw"}
OBSTACLE_CLASSES = VEHICLE_CLASSES | {"person", "chair", "table", "dining table", "bench", "stairs", "fire hydrant",
                                      "pole", "box", "suitcase", "bicycle", "dog", "door", "desk", "couch",
                                      "potted plant", "houseplant", "wheelchair", "barrel", "traffic cone"}

POS_EN = {"left": "on your left", "ahead": "in front of you", "right": "on your right"}
POS_HI = {"left": "आपकी बाईं ओर", "ahead": "आपके सामने", "right": "आपकी दाईं ओर"}
NUM_HI = {1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस"}
NUM_EN = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

IRREGULAR_PLURALS = {"person": "people", "man": "men", "woman": "women", "child": "children", "stairs": "stairs",
                     "glasses": "glasses", "footwear": "footwear", "clothing": "clothing", "mouse": "mice",
                     "knife": "knives", "shelf": "shelves", "bus": "buses", "box": "boxes", "glass": "glasses",
                     "bench": "benches", "couch": "couches", "dining table": "tables", "cell phone": "phones"}


def plural(name: str, n: int) -> str:
    if n == 1:
        return name
    if name in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[name]
    if name.endswith(("s", "x", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and name[-2:-1] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def object_hi(name: str) -> str:
    return OBJECT_HI.get(name.lower(), name)


# --------------------------------------------------------------------------- fixed UI / speech phrases
PHRASES = {
    "obstacle_ahead": {"en": "Warning! There appears to be {obj} in front of you.",
                       "hi": "सावधान! आपके सामने {obj} दिखाई दे रहा है।"},
    "vehicle_ahead": {"en": "Warning! A {obj} appears large in view ahead. It may be close.",
                      "hi": "सावधान! सामने एक {obj} बड़ा दिखाई दे रहा है। यह पास हो सकता है।"},
    "obstacle_banner": {"en": "OBSTACLE AHEAD", "hi": "सामने बाधा"},
    "vehicle_banner": {"en": "VEHICLE AHEAD", "hi": "सामने वाहन"},
    "nothing_detected": {"en": "No objects detected clearly. This does not mean the way is safe.",
                         "hi": "कोई वस्तु साफ़ नहीं दिखी। इसका मतलब यह नहीं कि रास्ता सुरक्षित है।"},
    "sign_says": {"en": "The text says: {text}", "hi": "लिखा है: {text}"},
    "no_text": {"en": "I could not find readable text.", "hi": "मुझे पढ़ने योग्य कोई लिखावट नहीं मिली।"},
    "not_ready": {"en": "The vision model is still loading.", "hi": "दृष्टि मॉडल अभी लोड हो रहा है।"},
    "no_camera": {"en": "The camera is not running.", "hi": "कैमरा चालू नहीं है।"},
    "thinking": {"en": "Looking.", "hi": "देख रहा हूँ।"},
    "didnt_hear": {"en": "I did not catch the question. Please try again.",
                   "hi": "मैं सवाल समझ नहीं पाया। कृपया फिर से पूछें।"},
    "started_vi": {"en": "Visual assistance started.", "hi": "दृष्टि सहायता शुरू हो गई है।"},
    "started_deaf": {"en": "Hearing assistance started.", "hi": "श्रवण सहायता शुरू हो गई है।"},
    "stopped": {"en": "Assistance stopped.", "hi": "सहायता बंद हो गई है।"},
    "fallback_prefix": {"en": "(basic description, FastVLM unavailable) ", "hi": "(सामान्य विवरण, FastVLM उपलब्ध नहीं) "},
    "uncertain": {"en": "I am not sure. I cannot see that clearly.", "hi": "मुझे पक्का नहीं पता। वह साफ़ दिखाई नहीं दे रहा।"},
}


def t(key: str, lang: str, **kw) -> str:
    d = PHRASES[key]
    return d.get(lang, d["en"]).format(**kw)
