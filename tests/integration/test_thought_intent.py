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

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "FRAGMENTS")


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


def _recall(line, *told):
    from debilgi.language.generative_planner import _plan_recall
    from debilgi.language.semantic_graph import extract_meanings

    records = tuple(r for i, text in enumerate(told) for r in extract_meanings(text, f"e{i}"))
    structure = analyze_structured_utterance(line)
    context = SimpleNamespace(written_prompt=line, prompt=line, meaning_records=records,
                              structure=structure, single_places=frozenset(
                                  {("жить", "location", "present")}))
    return _plan_recall(context, reader_goal(structure))


def test_a_person_putting_their_word_right_is_taken_at_it(flags):
    flags.setenv("DEBILGI_THOUGHT_DISPUTE", "1")
    assert _recall("Нет, я живу в Томске", "Я живу в Омске") == ()
    # a word that goes the other way unannounced is still held up against the old one
    (plan,) = _recall("Я живу в Томске", "Я живу в Омске")
    assert plan.operation == "recall_own_word"


def test_off_the_old_word_is_held_up_even_when_put_right(base):
    base.setenv("DEBILGI_THOUGHT_DISPUTE", "1")
    (plan,) = _recall("Нет, я живу в Томске", "Я живу в Омске")
    assert plan.operation == "recall_own_word"
