"""Going against a word said before (``DEBILGI_THOUGHT_DISPUTE``): a correction turn is marked so
answers to it are learned apart, and a «нет» about something else does not count against the
agent's reply. Off: as before."""

from datetime import UTC, datetime

import pytest

from debilgi.events.models import Event, EventType
from debilgi.experience.meaning_intents import _puts_right_something_else
from debilgi.language import dialogue_learning, structured_utterance
from debilgi.language.semantic_graph import parse_proposition


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        dialogue_learning.turn_features.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def flags(monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "FRAGMENTS", "DISPUTE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def said(text):
    return Event("e", 1, 2, 3, None, EventType.MESSAGE_CREATED,
                 datetime(2026, 11, 14, 12, tzinfo=UTC), {"content": text}, "test")


def claim(lemma):
    return {"clause_kind": "statement", "predicate": {"lemma": lemma}}


def test_a_correction_turn_is_marked(flags):
    assert "dispute:correction" in dialogue_learning.turn_features("Не, я из Бишкека")
    assert "dispute:correction" not in dialogue_learning.turn_features("Я из Бишкека")


def test_off_no_mark(monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "FRAGMENTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_DISPUTE", raising=False)
    assert "dispute:correction" not in dialogue_learning.turn_features("Нет, я из Бишкека")
    assert not _puts_right_something_else(said("Нет, я живу в Бишкеке"), claim("работать"))


def test_a_no_about_something_else_is_not_about_the_reply(flags):
    # after «Ты работаешь сварщиком»: the person changes where they live, not their work
    assert _puts_right_something_else(said("Нет, я живу в Бишкеке"), claim("работать"))
    # after «Ты живёшь в Москве»: it is about what the reply said
    assert not _puts_right_something_else(said("Нет, я живу в Бишкеке"), claim("жить"))
    # a question the agent asked is not put right
    assert not _puts_right_something_else(
        said("Нет, я живу в Бишкеке"), {"clause_kind": "question", "predicate": {"lemma": "x"}})
