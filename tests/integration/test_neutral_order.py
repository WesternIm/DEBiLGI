"""A named subject behind its verb loses to the neutral order (``DEBILGI_THOUGHT_ORDER``)."""

from types import SimpleNamespace

import pytest

from debilgi.language.arbitration import _marked_order


def candidate(text, order, kind="statement"):
    return SimpleNamespace(text=text, metadata={
        "role_order": order, "message_plan": {"claim": {"clause_kind": kind}}})


@pytest.fixture
def order_on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_ORDER", "1")


def test_a_named_subject_behind_the_verb_is_marked(order_on):
    assert _marked_order(candidate("Пьёт Маша кофе.",
                                   ["predicate", "subject", "direct_object"])) > 0
    assert _marked_order(candidate("Маша пьёт кофе.",
                                   ["subject", "predicate", "direct_object"])) == 0


def test_a_question_keeps_its_order_free(order_on):
    assert _marked_order(candidate("Пьёт ли Маша кофе?",
                                   ["predicate", "subject", "direct_object"], "question")) == 0


def test_off_marks_only_personal_subjects(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_ORDER", raising=False)
    assert _marked_order(candidate("Пьёт Маша кофе.",
                                   ["predicate", "subject", "direct_object"])) == 0
