"""What the person does with a line decides the reply (``DEBILGI_THOUGHT_INTENT``): a line that
tells or sets a thought to hold gets no «не знаю, …ли…» about itself, and a question put to the
agent about a question it holds («Ты помнишь, где я живу?») is the held question. Grammar alone:
no verb is named. Off: as before."""

from types import SimpleNamespace

import pytest

from debilgi.language.communication import reader_goal
from debilgi.language.generative_planner import _tells, knowledge_limit_plan
from debilgi.language.semantic_graph import embedded_question
from debilgi.language.structured_utterance import analyze_structured_utterance

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE")


@pytest.fixture
def base(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_INTENT", raising=False)
    return monkeypatch


@pytest.fixture
def flags(base):
    base.setenv("DEBILGI_THOUGHT_INTENT", "1")
    return base


def tells(line):
    structure = analyze_structured_utterance(line)
    return _tells(structure, reader_goal(structure))


def test_lines_that_ask_nothing_are_told(flags):
    assert tells("Я живу в Омске")
    assert tells("Представь, что я живу в Москве")
    assert not tells("где я живу?")
    assert not tells("Я ведь в Омске живу?")
    assert not tells("Скажи, где я живу")


def test_a_question_about_a_held_question_is_the_held_one(flags):
    assert embedded_question("Ты помнишь, где я живу?") == "где я живу?"
    assert embedded_question("Помнишь, где я живу?") == "где я живу?"
    assert embedded_question("Вася знает, где я живу?") is None
    assert embedded_question("где я живу?") is None


def _limit(line):
    from debilgi.language.canonical_claims import ClaimQuery

    query = ClaimQuery(1, 2, 3, "2026-11-15T14:00:00+00:00", "e", "жить",
                       (("subject", "discord:user:3"),))
    context = SimpleNamespace(claim_result=SimpleNamespace(status="Unknown", query=query),
                              structure=analyze_structured_utterance(line),
                              response_options=())
    return knowledge_limit_plan(context)


def test_a_told_line_gets_no_limit_about_itself(flags):
    assert _limit("Я живу в Омске") is None


def test_off_a_told_line_may_get_one(base):
    assert _limit("Я живу в Омске") is not None
