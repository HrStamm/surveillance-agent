"""Every string that can appear on screen (Danish and English), and number formatting.

Also the single source of the activity to risk lookup (spec 5.3).
"""

from typing import Literal, NamedTuple

from doorwatch.schemas import Activity, CueName, RiskLevel, State

Lang = Literal["da", "en"]


class ActivityInfo(NamedTuple):
    risk: RiskLevel | None  # None: keeps the previous risk
    da: str
    en: str


_EMPTY = RiskLevel.EMPTY
_NORMAL = RiskLevel.NORMAL
_SUSPICIOUS = RiskLevel.SUSPICIOUS
_BREAK_IN = RiskLevel.BREAK_IN
A = Activity

ACTIVITY_TABLE: dict[Activity, ActivityInfo] = {
    A.NO_PERSON: ActivityInfo(_EMPTY, "Ingen i billedet", "No one in view"),
    A.UNCLEAR: ActivityInfo(None, "Uklart", "Unclear"),
    A.WALKING_PAST: ActivityInfo(_NORMAL, "Går forbi", "Walking past"),
    A.APPROACHING: ActivityInfo(_NORMAL, "Nærmer sig", "Approaching"),
    A.UNLOCKING_DOOR: ActivityInfo(_NORMAL, "Låser sig ind", "Unlocking the door"),
    A.ENTERING: ActivityInfo(_NORMAL, "Går ind", "Going in"),
    A.LEAVING: ActivityInfo(_NORMAL, "Går ud", "Leaving"),
    A.RINGING_OR_KNOCKING: ActivityInfo(_NORMAL, "Ringer på", "Ringing the bell"),
    A.DELIVERING_PACKAGE: ActivityInfo(_NORMAL, "Afleverer pakke", "Delivering a parcel"),
    A.WAITING: ActivityInfo(_NORMAL, "Venter", "Waiting"),
    A.HOUSEHOLD_ACTIVITY: ActivityInfo(_NORMAL, "Almindelig aktivitet", "Everyday activity"),
    A.LOITERING: ActivityInfo(_SUSPICIOUS, "Bliver hængende ved huset", "Loitering"),
    A.PEERING_IN: ActivityInfo(_SUSPICIOUS, "Kigger ind ad vinduet", "Peering inside"),
    A.TESTING_HANDLE: ActivityInfo(_SUSPICIOUS, "Tager i håndtaget", "Trying the handle"),
    A.SNEAKING: ActivityInfo(_SUSPICIOUS, "Lister rundt", "Sneaking"),
    A.FORCING_DOOR: ActivityInfo(_BREAK_IN, "Bryder døren op", "Forcing the door"),
    A.FORCING_WINDOW: ActivityInfo(_BREAK_IN, "Bryder vinduet op", "Forcing a window"),
    A.PICKING_LOCK: ActivityInfo(_BREAK_IN, "Dirker låsen op", "Picking the lock"),
    A.CLIMBING_THROUGH_WINDOW: ActivityInfo(
        _BREAK_IN, "Kravler gennem vinduet", "Climbing through a window"
    ),
    A.TAKING_ITEMS: ActivityInfo(_BREAK_IN, "Tager ting med", "Taking items"),
    A.SEARCHING_ROOMS: ActivityInfo(_BREAK_IN, "Gennemsøger rummet", "Searching the room"),
}

_STATES: dict[State, dict[Lang, str]] = {
    State.IDLE: {"da": "INGEN AKTIVITET", "en": "NO ACTIVITY"},
    State.NORMAL: {"da": "NORMAL", "en": "NORMAL"},
    State.SUSPICIOUS: {"da": "MISTÆNKELIG ADFÆRD", "en": "SUSPICIOUS"},
    State.ALERT: {"da": "INDBRUD", "en": "BREAK-IN"},
}
_ANALYSING: dict[Lang, str] = {"da": "ANALYSERER", "en": "ANALYSING"}

_CUES: dict[CueName, dict[Lang, str]] = {
    CueName.IN_ENTRY_ZONE: {"da": "Ved indgangen", "en": "At the entrance"},
    CueName.DWELL: {"da": "Bliver længe", "en": "Staying long"},
    CueName.CROUCHING: {"da": "Sidder på hug", "en": "Crouching"},
    CueName.ARM_RAISED: {"da": "Løftet arm", "en": "Arm raised"},
    CueName.STRIKE_MOTION: {"da": "Hurtig bevægelse", "en": "Fast movement"},
    CueName.REPEATED_STRIKES: {
        "da": "Gentagne hurtige bevægelser",
        "en": "Repeated fast movements",
    },
    CueName.LOOKING_AROUND: {"da": "Ser sig omkring", "en": "Looking around"},
    CueName.SNEAKING_GAIT: {"da": "Lister", "en": "Sneaking gait"},
    CueName.HANDS_AT_LOCK: {"da": "Hænder ved låsen", "en": "Hands at the lock"},
    CueName.LEFT_THROUGH_ENTRY: {
        "da": "Forsvandt ved indgangen",
        "en": "Left view at the entrance",
    },
    CueName.MOTION_NO_PERSON: {"da": "Bevægelse uden person", "en": "Motion, no person"},
}

_UI: dict[str, dict[Lang, str]] = {
    "rec": {"da": "REC", "en": "REC"},
    "confidence": {"da": "KONFIDENS", "en": "CONFIDENCE"},
    "risk": {"da": "RISIKO", "en": "RISK"},
    "timeline": {"da": "TIDSLINJE", "en": "TIMELINE"},
    "alert_banner": {
        "da": "INDBRUD · alarm efter {seconds}",
        "en": "BREAK-IN · alert after {seconds}",
    },
    "footer_pose": {"da": "Pose: {model}, {fps} fps", "en": "Pose: {model}, {fps} fps"},
    "footer_pose_plain": {"da": "Pose: {model}", "en": "Pose: {model}"},
    "zone_entry": {"da": "INDGANG", "en": "ENTRY"},
    "footer_reasoner_local": {
        "da": "Vurdering: {model}, lokalt",
        "en": "Reasoning: {model}, local",
    },
    "footer_reasoner": {"da": "Vurdering: {model}", "en": "Reasoning: {model}"},
    "footer_latency": {"da": "svartid {seconds} (median)", "en": "latency {seconds} (median)"},
    "runs_locally": {
        "da": "Kører lokalt på {device_label}",
        "en": "Runs locally on {device_label}",
    },
    "staged_note": {
        "da": "Proof of concept · iscenesatte optagelser",
        "en": "Proof of concept · staged footage",
    },
}

# key -> language -> (singular, plural)
_COUNTS: dict[str, dict[Lang, tuple[str, str]]] = {
    "clips": {"da": ("klip", "klip"), "en": ("clip", "clips")},
    "alerts": {"da": ("alarm", "alarmer"), "en": ("alert", "alerts")},
    "false_alarms": {
        "da": ("falsk alarm", "falske alarmer"),
        "en": ("false alarm", "false alarms"),
    },
}


def activity_text(activity: Activity, lang: Lang) -> str:
    info = ACTIVITY_TABLE[activity]
    return {"da": info.da, "en": info.en}[lang]


def activity_risk(activity: Activity) -> RiskLevel | None:
    return ACTIVITY_TABLE[activity].risk


def state_text(state: State, lang: Lang, analysing: bool = False) -> str:
    return _ANALYSING[lang] if analysing else _STATES[state][lang]


def cue_text(cue: CueName, lang: Lang) -> str:
    return _CUES[cue][lang]


def ui(key: str, lang: Lang, **fmt: object) -> str:
    """Interface string. Raises `KeyError` on an unknown key or a missing placeholder.

    Placeholders are inserted as given: pass `{seconds}` through `fmt_seconds` first.
    """
    return _UI[key][lang].format(**fmt)


def count_text(key: str, n: int, lang: Lang) -> str:
    singular, plural = _COUNTS[key][lang]
    return f"{n} {singular if n == 1 else plural}"


def fmt_number(value: float, decimals: int, lang: Lang) -> str:
    text = f"{value:.{decimals}f}"
    return text.replace(".", ",") if lang == "da" else text


def fmt_seconds(value: float, lang: Lang, decimals: int = 1) -> str:
    return f"{fmt_number(value, decimals, lang)} s"


def fmt_percent(fraction: float, lang: Lang) -> str:
    number = fmt_number(fraction * 100, 0, lang)
    return f"{number} %" if lang == "da" else f"{number}%"


def fmt_timecode(t_seconds: float) -> str:
    """mm:ss.d, the same in both languages."""
    minutes, tenths = divmod(round(t_seconds * 10), 600)
    return f"{minutes:02d}:{tenths // 10:02d}.{tenths % 10}"


def all_strings(lang: Lang) -> list[str]:
    """Every string without placeholders, plus every activity, state and cue label."""
    return [
        *(activity_text(a, lang) for a in Activity),
        *(state_text(s, lang) for s in State),
        _ANALYSING[lang],
        *(cue_text(c, lang) for c in CueName),
        *(v[lang] for v in _UI.values() if "{" not in v[lang]),
    ]
