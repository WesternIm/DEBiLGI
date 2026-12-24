"""A question that offers two things, and «в» after «есть» (``DEBILGI_THOUGHT_READING``).

«типо у тебя есть желание или страх в этом?» was not read at all: a line with «или» was
refused, and after «у тебя есть» the letter-noun reading of «в» won over the preposition. A
question with «или» is read as two questions, each marked as one of the alternatives, and the
agent that knows neither retells the question asked. A statement with «или» says neither and
stays unread. Off: as before."""

import pytest

from debilgi.language.generative_planner import _offered_question
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import conditional, read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "FRAGMENTS")


@pytest.fixture
def flags(monkeypatch):
    for flag in (*_FLAGS, "READING"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    return monkeypatch


def _roles(thought):
    return [(d.role, d.argument.head.lemma) for d in thought.dependencies]


def _part(line, surface):
    return next(t for t in analyze_structured_utterance(line).tokens if t.surface == surface)


def test_v_after_est_is_a_preposition(flags):
    for line in ("у тебя есть дом в Москве?", "у Оли есть брат в Москве",
                 "у тебя есть желание в этом?"):
        assert _part(line, "в").part_of_speech == "preposition"
    assert _part("у тебя есть буква в?", "в").part_of_speech == "noun"  # nothing follows


def test_v_after_est_off_as_before(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_READING", raising=False)
    # (a line no other test read: readings are kept once read)
    assert _part("у Пети есть дом в Омске?", "в").part_of_speech == "noun"


def test_a_question_offering_two_things_is_two_alternatives(flags):
    one, other = read_thoughts("типо у тебя есть желание или страх в этом?")
    assert one.clause_kind == other.clause_kind == "question"
    assert "alternative" in one.evidence and "alternative" in other.evidence
    assert _roles(one) == [("subject", "желание"), ("topic", "я"), ("location", "это")]
    assert _roles(other) == [("subject", "страх"), ("topic", "я"), ("location", "это")]
    assert len(read_thoughts("Маша пьёт кофе или чай?")) == 2
    # a statement says neither, only that the one is so where the other is not
    assert all(conditional(t) for t in read_thoughts("Маша пьёт кофе или чай"))


def test_the_limit_retells_the_whole_question(flags):
    question = _offered_question(
        analyze_structured_utterance("у тебя есть желание или страх в этом?"))
    assert question is not None and "alternative" not in question.evidence
    subject = next(d for d in question.dependencies if d.role == "subject").argument
    assert subject.head.lemma == "желание"
    assert [p.lemma for p in subject.postmodifiers] == ["или", "страх"]
    assert any("или страх" in s.text for s in realize_thought(question, limit=3))
    assert _offered_question(analyze_structured_utterance("у тебя есть страх?")) is None


def test_off_nothing_is_offered(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_READING", raising=False)
    assert read_thoughts("у тебя есть желание или страх?") == ()
    assert _offered_question(analyze_structured_utterance("у тебя есть желание или страх?")) is None
