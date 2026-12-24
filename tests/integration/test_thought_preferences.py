"""What the agent likes, from its own choices (``DEBILGI_THOUGHT_PREFERENCES``).

A thing the agent took more often than chance where other ways were open is liked, one it
passed over is not; a thing every way had says nothing. A verb is one for liking when people who
say it of a thing come back to the thing later more than after their other words about
themselves. Asked with such a verb, the agent says a guess about itself, grounded in its
choices; with another verb, or no ground, nothing. Off: as before."""

from types import SimpleNamespace

import pytest

from debilgi.language.communication import reader_goal
from debilgi.language.generative_planner import _plan_own_taste
from debilgi.language.preferences import (
    Interest,
    Taste,
    interests,
    liking_verbs,
    own_choices,
    pull,
)
from debilgi.language.structured_utterance import analyze_structured_utterance

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "FRAGMENTS")


@pytest.fixture
def flags(monkeypatch):
    for flag in (*_FLAGS, "PREFERENCES"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    return monkeypatch


def _choice(taken, *ways):
    return (taken, [{"plan_key": key, "terms": list(terms)} for key, terms in ways])


def test_a_thing_taken_over_chance_is_liked_and_one_everywhere_says_nothing():
    choices = [
        _choice("a", ("a", ("собака", "дота")), ("b", ("кошка", "дота"))),
        _choice("a", ("a", ("собака",)), ("b", ("кошка",))),
        _choice("c", ("c", ("собака",)), ("d", ("кошка",)), ("e", ())),
        _choice("f", ("f", ("кошка",)), ("g", ("собака",))),
    ]
    tastes = own_choices(choices)
    assert tastes["собака"] == Taste(3, pytest.approx(1 / 2 + 1 / 2 + 1 / 3 + 1 / 2), 4)
    assert tastes["собака"].lift > 1 and tastes["кошка"].lift < 1
    assert "дота" not in tastes  # every way had it: the server's topic, not the agent's taste
    assert tastes["собака"].known
    # a choice with one way open is no choice
    assert own_choices([_choice("a", ("a", ("собака",)))]) == {}


def test_a_verb_for_liking_is_one_after_which_people_come_back_to_the_thing():
    said = {
        "oля": [("любить", ("собака",), "1", True), ("гулять", ("собака", "парк"), "2", False)],
        "петя": [("любить", ("шахматы",), "1", True), ("играть", ("шахматы",), "2", True)],
        "миша": [("знать", ("петя",), "1", True), ("купить", ("хлеб",), "2", False)],
        "лена": [("знать", ("оля",), "1", True), ("видеть", ("кошка",), "2", False)],
    }
    assert liking_verbs(said) == frozenset({"любить"})


def _context(line, tastes, verbs=frozenset({"любить", "нравиться"})):
    structure = analyze_structured_utterance(line)
    return SimpleNamespace(written_prompt=line, prompt=line, structure=structure,
                           own_tastes=tastes, liking_verbs=verbs,
                           hedges=(("наверное", 3),)), reader_goal(structure)


_TASTES = {"собака": Taste(4, 1.5, 4), "кошка": Taste(0, 1.5, 4), "рыба": Taste(1, 0.5, 1)}


def test_asked_with_a_verb_for_liking_it_answers_from_its_choices(flags):
    (plan,) = _plan_own_taste(*_context("ты любишь собак?", _TASTES))
    claim = plan.plan.claim
    assert plan.operation == "infer_on_records" and plan.premises[0].kind == "own_choice"
    assert claim.clause_kind == "statement" and not claim.negated
    assert "hedge:наверное" in claim.evidence
    (plan,) = _plan_own_taste(*_context("тебе нравятся кошки?", _TASTES))
    assert plan.plan.claim.negated
    (plan,) = _plan_own_taste(*_context("что ты любишь?", _TASTES))
    assert any(d.argument.head.lemma == "собака" for d in plan.plan.claim.dependencies)


def test_no_ground_no_verb_or_no_word_for_a_guess_and_nothing_is_said(flags):
    assert _plan_own_taste(*_context("ты любишь рыбу?", _TASTES)) == ()  # chosen about once
    assert _plan_own_taste(*_context("ты боишься собак?", _TASTES)) == ()  # no verb for liking
    context, goal = _context("ты любишь собак?", _TASTES)
    context.hedges = ()
    assert _plan_own_taste(context, goal) == ()


def test_a_name_of_its_own_move_is_no_thing_it_likes(flags, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_HEARD", "1")
    moves = {**_TASTES, "appraise": Taste(9, 1.5, 9)}
    (plan,) = _plan_own_taste(*_context("что ты любишь?", moves))
    assert any(d.argument.head.lemma == "собака" for d in plan.plan.claim.dependencies)
    verbs = frozenset({"быть"})
    assert _plan_own_taste(*_context("а ты как?", moves, verbs)) == ()


def test_off_nothing(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_PREFERENCES", raising=False)
    assert _plan_own_taste(*_context("ты любишь собак?", _TASTES)) == ()


def test_interest_follows_what_talk_of_a_thing_still_teaches():
    def at(minute):
        return f"2026-12-01T10:{minute:02d}:00+00:00"

    visits = [(at(m), {"собака"} if m % 2 == 0 else {"кошка"}, at(m + 1)) for m in range(0, 20)]
    # after each turn on dogs people said something new about dogs; on cats, nothing new
    learned = [(at(m)[:-9] + ":30+00:00", frozenset({"собака"})) for m in range(0, 20, 2)]
    found = interests(visits, learned)
    assert found["собака"].known and found["собака"].lift > 1
    assert found["кошка"].lift < 1
    # only its last turns count: a thing that taught once and no longer does fades
    stale = [(at(m), {"рыба"}, at(m + 1)) for m in range(0, 10)]
    once = [(at(m)[:-9] + ":30+00:00", frozenset({"рыба"})) for m in range(0, 4)]
    assert interests([*visits, *stale], [*learned, *once])["рыба"].taught == 0


def test_the_pull_of_a_thing_is_liking_and_interest_together():
    tastes = {"собака": Taste(4, 1.5, 4), "кошка": Taste(0, 1.5, 4)}
    assert pull("собака", tastes, {}) > 0 > pull("кошка", tastes, {})
    assert pull("рыба", tastes, {}) == 0.0
    taught = {"собака": Interest(5, 0, 0.5)}
    assert pull("собака", tastes, taught) < pull("собака", tastes, {})
