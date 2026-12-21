"""Habits of a person and the surprise when a day goes otherwise (``DEBILGI_THOUGHT_HABITS``).

A doing the person told of themselves on three different days at the same time of day is an
expectation; another doing told at that time, the habit not told that day, is a surprise, and
what the agent asks about is the habit itself. How sure the expectation is comes from the days
the person said they did it and did not (Laplace's rule of succession); a day they said nothing
of it is no evidence. The agent keeps how its surprises turned out, and the answer to its own
question is not held up against the habit. The person's own phrase given back is not judged by
the dictionary («в доту»), and the «не» of an asked negated thought is not a hedge. Off: as
before.
"""

import math
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from debilgi.language.arbitration import _own_phrases
from debilgi.language.habits import surprise, track_record
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance
from debilgi.language.surface_coherence import evaluate_surface

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "FRAGMENTS")
_NOW = datetime(2026, 12, 21, 19, 30, tzinfo=UTC)


@pytest.fixture
def flags(monkeypatch):
    for flag in (*_FLAGS, "HABITS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    return monkeypatch


def told(line):
    return tuple(read_thoughts(analyze_structured_utterance(line), perspective="user"))


def rows(line, days, hour=19):
    thought = told(line)[0]
    return [(thought, (_NOW.replace(hour=hour) - timedelta(days=d)).isoformat(), f"e{d}")
            for d in days]


def test_a_doing_on_three_evenings_is_expected_and_another_is_a_surprise(flags):
    found = surprise(rows("я играю в доту", (1, 2, 3)), told("я читаю книгу"), _NOW, None)
    assert found is not None
    assert found.habit.predicate.lemma == "играть"
    assert found.days == 3
    assert found.expected == pytest.approx(4 / 5)
    assert found.sources == ("e1", "e2", "e3")


def test_two_days_may_be_chance(flags):
    assert surprise(rows("я играю в доту", (1, 2)), told("я читаю книгу"), _NOW, None) is None


def test_the_habit_told_today_holds(flags):
    before = rows("я играю в доту", (0, 1, 2, 3))
    assert surprise(before, told("я читаю книгу"), _NOW, None) is None
    assert surprise(rows("я играю в доту", (1, 2, 3)), told("я играю в доту"), _NOW,
                    None) is None


def test_another_time_of_day_is_no_expectation(flags):
    morning = rows("я играю в доту", (1, 2, 3), hour=8)
    assert surprise(morning, told("я читаю книгу"), _NOW, None) is None


def test_a_day_of_other_doings_is_no_evidence_against_the_habit(flags):
    before = [*rows("я играю в доту", (1, 2, 3)), *rows("я читаю книгу", (4, 5))]
    found = surprise(before, told("я читаю книгу"), _NOW, None)
    assert found is not None and found.expected == pytest.approx(4 / 5)


def test_a_day_said_against_is_an_exception_and_days_against_make_it_fade(flags):
    habit = rows("я играю в доту", (2, 3, 4))
    found = surprise([*habit, *rows("сегодня не играю", (1,))], told("я читаю книгу"), _NOW,
                     None)
    assert found is not None and found.against == 1
    assert found.expected == pytest.approx(4 / 6)
    assert found.bits == pytest.approx(-math.log2(1 - 4 / 6))
    faded = [*habit, *rows("я не играю в доту", (1, 5, 6))]
    assert surprise(faded, told("я читаю книгу"), _NOW, None) is None


def test_said_today_that_it_does_not_hold_is_no_surprise(flags):
    habit = rows("я играю в доту", (1, 2, 3))
    assert surprise([*habit, *rows("сегодня не играю", (0,))], told("я читаю книгу"), _NOW,
                    None) is None
    assert surprise(habit, told("я сегодня не играю, я читаю книгу"), _NOW, None) is None


def test_a_doing_said_with_its_things_left_out_is_a_day_of_the_habit(flags):
    before = [*rows("я играю в доту", (2, 3, 4)), *rows("нет, играю", (1,))]
    found = surprise(before, told("я читаю книгу"), _NOW, None)
    assert found is not None and found.days == 4 and found.expected == pytest.approx(5 / 6)
    assert surprise(rows("нет, играю", (1, 2, 3)), told("я читаю книгу"), _NOW, None) is not None


def test_the_record_of_its_own_surprises(flags):
    habit = told("я играю в доту")[0]
    asked = [(habit, _NOW - timedelta(days=d, minutes=5)) for d in (1, 2, 3)]
    said = [(told("я не играю в доту")[0], (_NOW - timedelta(days=1)).isoformat(), "a"),
            (habit, (_NOW - timedelta(days=2)).isoformat(), "b"),
            (told("я читаю книгу")[0], (_NOW - timedelta(days=3)).isoformat(), "c")]
    assert track_record(asked, said, None) == (1, 1)


def test_the_persons_own_phrase_is_not_judged_by_the_dictionary(flags):
    habit = told("я играю в доту")[0]
    premise = SimpleNamespace(kind="learned_fact", text="habit", thought=habit)
    assert "preposition_case_mismatch" in evaluate_surface("Ты не играешь в доту?").hard_issues
    phrases = _own_phrases((premise,))
    assert ("в", "доту") in phrases
    assert not evaluate_surface("Ты не играешь в доту?", own_phrases=phrases).hard_issues


def test_off_the_dictionary_judges_as_before(flags):
    habit = told("я играю в доту")[0]
    flags.delenv("DEBILGI_THOUGHT_HABITS")
    premise = SimpleNamespace(kind="learned_fact", text="habit", thought=habit)
    assert _own_phrases((premise,)) == frozenset()


def _recall(line, told, asked=None):
    from debilgi.language.communication import reader_goal
    from debilgi.language.generative_planner import _plan_recall
    from debilgi.language.semantic_graph import extract_meanings

    records = tuple(extract_meanings(told, "e0"))
    structure = analyze_structured_utterance(line)
    prior = None
    if asked is not None:
        (question,) = read_thoughts(analyze_structured_utterance(asked), perspective="agent")
        prior = {"plan": {"claim": asdict(question)}}
    context = SimpleNamespace(written_prompt=line, prompt=line, meaning_records=records,
                              structure=structure, single_places=frozenset(),
                              prior_bot_turn=prior)
    return _plan_recall(context, reader_goal(structure))


def test_the_answer_to_its_own_question_is_not_held_up_against_the_habit(flags):
    flags.setenv("DEBILGI_THOUGHT_DISPUTE", "1")
    (plan,) = _recall("я сегодня не играю в доту", "я играю в доту")
    assert plan.operation == "recall_own_word"
    assert _recall("я сегодня не играю в доту", "я играю в доту",
                   asked="Ты не играешь в доту?") == ()
