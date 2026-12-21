"""Asking back only what was not understood (``DEBILGI_THOUGHT_ANSWER``): a question the thought
reader reads whole about a person other than the agent is understood, so the agent says it does
not know instead of «о чём ты спрашиваешь?». Off: as before."""

from types import SimpleNamespace

import pytest

from debilgi.language import structured_utterance
from debilgi.language.generative_planner import read_whole_question
from debilgi.language.semantic_graph import parse_proposition


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


def asked(text):
    thought = read_whole_question(SimpleNamespace(written_prompt=text, prompt=text))
    return None if thought is None else thought.focus_role


@pytest.mark.parametrize("text, role", [
    ("Откуда я?", "location"), ("Кем я работаю?", "direct_object"),
    ("А откуда он?", "location"), ("Где живёт Петя?", "location"),
])
def test_a_question_about_a_person_is_read_whole(monkeypatch, text, role):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "FRAGMENTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    assert asked(text) == role


@pytest.mark.parametrize("text", [
    "Норм, сам как?",  # not read: asking back is honest
    "Сколько у меня братьев?",
    "Как дела?",  # of a thing, not of a person
    "Что ты хочешь?",  # of the agent itself: its own way
])
def test_other_turns_are_left_as_before(monkeypatch, text):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "FRAGMENTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    assert asked(text) is None


def test_off(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_ANSWER", raising=False)
    assert asked("Откуда я?") is None
