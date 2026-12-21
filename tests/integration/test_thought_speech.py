"""What is thought is said (``DEBILGI_THOUGHT_SPEECH``): what someone thinks is told as theirs
(«Вася думает, что Тимур врёт»), asked what they think or whether it is so, and a thought held
no longer is told with its «не»; the held clause keeps a name's capital. Off: nothing of it."""

from types import SimpleNamespace

import pytest

from debilgi.language import dialogue_learning, structured_utterance
from debilgi.language.communication import ResponseComposer, reader_goal
from debilgi.language.generative_planner import _said_as_theirs
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import (
    extract_meanings,
    moves_on_records,
    parse_proposition,
    read_thoughts,
)
from debilgi.language.structured_utterance import analyze_structured_utterance

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "BELIEFS",
          "REVISION", "READING")


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        dialogue_learning.turn_features.cache_clear()
        DEFAULT_MORPHOLOGY.analyze_sentence.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def base(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_SPEECH", raising=False)
    return monkeypatch


@pytest.fixture
def flags(base):
    base.setenv("DEBILGI_THOUGHT_SPEECH", "1")
    return base


def told(*lines):
    held = []
    for index, line in enumerate(lines):
        record = SimpleNamespace(meaning_id=f"m{index}", text=line, source_event_id=f"e{index}")
        held.extend((record, t) for t in read_thoughts(line, perspective="user"))
    return held


def say(question, held):
    structure = analyze_structured_utterance(question)
    asked = read_thoughts(question, perspective="user")[0]
    moves = moves_on_records(asked, tuple(t for _, t in held))
    plan = _said_as_theirs(asked, held, moves[0][0], moves, reader_goal(structure))
    if plan is None:
        return None
    return [s.text for s in ResponseComposer(structure).compose(plan.plan)]


TALK = ("Вася думает, что Тимур врёт", "Петя думает, что Тимур говорит правду")


def test_what_someone_thinks_is_told_as_theirs(flags):
    assert say("что думает Вася?", told(*TALK)) == ["Вася думает, что Тимур врёт."]


def test_whether_it_is_so_is_answered_by_whose_thought_it_is(flags):
    (text,) = say("врёт ли Тимур?", told(*TALK))
    assert "Вася" in text and "думает" in text and "Тимур врёт" in text


def test_a_thought_held_no_longer_is_told_with_its_no(flags):
    (text,) = say("что думает Вася?", told(*TALK, "Вася больше не думает, что Тимур врёт"))
    assert "не думает" in text and "Тимур врёт" in text


def test_told_as_so_it_is_not_told_as_anyones(flags):
    assert say("врёт ли Тимур?", told("Тимур врёт", *TALK)) is None


def test_a_held_thought_is_kept_in_one_record(flags):
    (record,) = extract_meanings("Вася думает, что Тимур врёт", "e1")
    assert [t.clause_kind for t in record.conclusions] == ["statement", "content"]


def test_off_the_capital_of_the_held_clause_is_lost(base):
    from debilgi.language.communication import _lower_start

    assert _lower_start("Тимур врёт") == "тимур врёт"
    base.setenv("DEBILGI_THOUGHT_SPEECH", "1")
    assert _lower_start("Тимур врёт") == "Тимур врёт"
    assert _lower_start("Ты не спишь") == "ты не спишь"
