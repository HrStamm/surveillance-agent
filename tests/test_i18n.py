import pytest

from doorwatch import i18n
from doorwatch.schemas import Activity, CueName, RiskLevel, State

SPEC_TABLE = """
no_person|empty|Ingen i billedet|No one in view
unclear|-|Uklart|Unclear
walking_past|normal|Går forbi|Walking past
approaching|normal|Nærmer sig|Approaching
unlocking_door|normal|Låser sig ind|Unlocking the door
entering|normal|Går ind|Going in
leaving|normal|Går ud|Leaving
ringing_or_knocking|normal|Ringer på|Ringing the bell
delivering_package|normal|Afleverer pakke|Delivering a parcel
waiting|normal|Venter|Waiting
household_activity|normal|Almindelig aktivitet|Everyday activity
loitering|suspicious|Bliver hængende ved huset|Loitering
peering_in|suspicious|Kigger ind ad vinduet|Peering inside
testing_handle|suspicious|Tager i håndtaget|Trying the handle
sneaking|suspicious|Lister rundt|Sneaking
forcing_door|break_in|Bryder døren op|Forcing the door
forcing_window|break_in|Bryder vinduet op|Forcing a window
picking_lock|break_in|Dirker låsen op|Picking the lock
climbing_through_window|break_in|Kravler gennem vinduet|Climbing through a window
taking_items|break_in|Tager ting med|Taking items
searching_rooms|break_in|Gennemsøger rummet|Searching the room
"""


def test_activity_table_matches_spec() -> None:
    rows = [line.split("|") for line in SPEC_TABLE.strip().splitlines()]
    expected = {
        Activity(name): (None if risk == "-" else RiskLevel(risk), da, en)
        for name, risk, da, en in rows
    }
    assert len(rows) == 21
    assert {k: tuple(v) for k, v in i18n.ACTIVITY_TABLE.items()} == expected


@pytest.mark.parametrize("lang", ["da", "en"])
def test_every_member_has_a_label(lang: i18n.Lang) -> None:
    labels = [i18n.activity_text(a, lang) for a in Activity]
    labels += [i18n.state_text(s, lang) for s in State]
    labels += [i18n.cue_text(c, lang) for c in CueName]
    assert all(labels)
    assert set(labels) <= set(i18n.all_strings(lang))
    assert not any("{" in s for s in i18n.all_strings(lang))


def test_danish_letters_and_analysing() -> None:
    assert i18n.activity_text(Activity.WALKING_PAST, "da") == "Går forbi"
    assert i18n.activity_text(Activity.FORCING_DOOR, "da") == "Bryder døren op"
    assert i18n.state_text(State.SUSPICIOUS, "da") == "MISTÆNKELIG ADFÆRD"
    assert i18n.state_text(State.IDLE, "da", analysing=True) == "ANALYSERER"
    assert i18n.activity_risk(Activity.UNCLEAR) is None


@pytest.mark.parametrize(
    ("key", "n", "da", "en"),
    [
        ("clips", 1, "1 klip", "1 clip"),
        ("clips", 2, "2 klip", "2 clips"),
        ("alerts", 0, "0 alarmer", "0 alerts"),
        ("alerts", 1, "1 alarm", "1 alert"),
        ("alerts", 2, "2 alarmer", "2 alerts"),
        ("false_alarms", 0, "0 falske alarmer", "0 false alarms"),
        ("false_alarms", 1, "1 falsk alarm", "1 false alarm"),
        ("false_alarms", 2, "2 falske alarmer", "2 false alarms"),
    ],
)
def test_counts(key: str, n: int, da: str, en: str) -> None:
    assert i18n.count_text(key, n, "da") == da
    assert i18n.count_text(key, n, "en") == en


def test_numbers() -> None:
    assert i18n.fmt_number(3.2, 1, "da") == "3,2"
    assert i18n.fmt_number(3.2, 1, "en") == "3.2"
    assert i18n.fmt_seconds(3.2, "da") == "3,2 s"
    assert i18n.fmt_seconds(3.2, "en") == "3.2 s"
    assert i18n.fmt_percent(0.87, "da") == "87 %"
    assert i18n.fmt_percent(0.87, "en") == "87%"
    assert i18n.fmt_timecode(7.3) == "00:07.3"
    assert i18n.fmt_timecode(59.96) == "01:00.0"


def test_ui() -> None:
    assert i18n.ui("alert_banner", "da", seconds="3,2 s") == "INDBRUD · alarm efter 3,2 s"
    with pytest.raises(KeyError):
        i18n.ui("nope", "da")
