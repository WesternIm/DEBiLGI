"""Stage Н4: habituation of clause skeletons (flag ``DEBILGI_HABITUATION``). A skeleton the agent
used lately in the channel tires, by boredom's decay; it orders wordings of one answer status only
and never enters B, so it never ranks an answer against a limit."""

import math
from types import SimpleNamespace

import pytest

from debilgi.experience.meaning_intents import (
    BOREDOM_DAY,
    PEER_WEIGHT,
    BoredomLedger,
    BoredomRow,
    decay_weight,
)
from debilgi.language.arbitration import ResponseArbitrator
from debilgi.language.communication import surface_construction

SAID = "Солнце светит днём."  # a statement with an intransitive verb
SAME = "Луна светит ночью."  # another one built the same way
OTHER = "Ты знаешь, что луна светит?"  # a question: another skeleton
HALF = 0.5 * BOREDOM_DAY


def row(n, text, *, age=60.0, person=True, skeleton=True):
    return BoredomRow(f"i:{n}", age, f"k:{n}", "retrieve_proposition", frozenset(), text,
                      f"r:{n}", text, None, person, frozenset(),
                      surface_construction(text) if skeleton else None)


def test_the_same_skeleton_tires_and_another_does_not():
    assert surface_construction(SAID) == surface_construction(SAME)
    assert surface_construction(SAID) != surface_construction(OTHER)
    ledger = BoredomLedger((row(1, SAID),), 0.6, HALF)
    tired = ledger.reading(text=SAME)
    assert tired.construction == pytest.approx(
        1.0 - math.exp(-0.6 * decay_weight(60.0, HALF)))
    assert ledger.reading(text=OTHER).construction == 0.0
    # kept apart from B: the meaning and the words are not repeated, so B stays 0
    assert tired.value == 0.0 and "construction" in tired.as_data()


def test_it_fades_with_time_and_the_room_counts_half():
    fresh = BoredomLedger((row(1, SAID),), 0.6, HALF).reading(text=SAME).construction
    old = BoredomLedger((row(1, SAID, age=3 * HALF),), 0.6, HALF).reading(text=SAME).construction
    room = BoredomLedger((row(1, SAID, person=False),), 0.6, HALF).reading(text=SAME).construction
    assert 0.0 < old < fresh and 0.0 < room < fresh
    assert PEER_WEIGHT < 1.0


def test_without_the_flag_there_is_no_reading():
    reading = BoredomLedger((row(1, SAID, skeleton=False),), 0.6, HALF).reading(text=SAME)
    assert reading.construction is None and "construction" not in reading.as_data()


def option(text, total, fatigue):
    candidate = SimpleNamespace(text=text, candidate_id=text, metadata={})
    return SimpleNamespace(candidate=candidate, total=total, spent=False, boredom=0.0,
                           marked_order=0.0, construction_fatigue=fatigue,
                           features=SimpleNamespace(as_dict=lambda: {}),
                           weighted_components={})


def test_the_surface_choice_prefers_a_fresh_skeleton_among_equals():
    used = option(SAME, 0.9, 0.4)
    fresh = option(OTHER, 0.8, 0.0)
    chosen, personal = ResponseArbitrator._deliberate_surface([used, fresh], used.candidate, ())
    assert chosen is fresh.candidate
    assert personal["features"][0]["construction_fatigue"] == 0.4
    # without fatigue (flag off) the higher score wins, as before
    calm = option(SAME, 0.9, 0.0)
    chosen, _ = ResponseArbitrator._deliberate_surface([calm, fresh], calm.candidate, ())
    assert chosen is calm.candidate
