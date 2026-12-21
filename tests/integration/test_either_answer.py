"""«X или Y?» answered on what the asker told here (``DEBILGI_THOUGHT_EITHER``)."""

from types import SimpleNamespace

import pytest

from debilgi.language.communication import ReaderGoal
from debilgi.language.generative_planner import _either_on_records
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    from tests.integration.test_night_unsaid import THINKING

    for name in (*THINKING, "DEBILGI_THOUGHT_READING", "DEBILGI_THOUGHT_EITHER"):
        monkeypatch.setenv(name, "1")


def offered(line):
    asked = [t for t in read_thoughts(line) if "alternative" in t.evidence]
    assert len(asked) == 2, line
    return asked


def held(*lines):
    return [(SimpleNamespace(meaning_id=f"m{n}", text=line, source_event_id=f"e{n}"), t)
            for n, line in enumerate(lines) for t in read_thoughts(line)]


def said(plans):
    (plan,) = plans
    claims = (plan.plan.claim, *plan.plan.additional_claims)
    return [{(d.role, d.argument.head.lemma) for d in c.dependencies} for c in claims]


GOAL = ReaderGoal(kind="polar", question_word=None, subject=(), predicate=None, addressed=True)


def test_the_offered_thing_the_records_hold(flags):
    plans = _either_on_records(offered("Маша пьёт чай или кофе?"), held("Маша пьёт кофе."), GOAL)
    assert said(plans) == [{("subject", "маша"), ("direct_object", "кофе")}]
    assert plans[0].plan.claim.clause_kind == "statement"


def test_both_when_both_hold_said_as_one(flags):
    plans = _either_on_records(offered("Оля любит чай или кофе?"),
                               held("Оля любит чай.", "Оля любит кофе."), GOAL)
    (claim,) = said(plans)
    assert claim == {("subject", "оля"), ("direct_object", "чай")}
    obj = next(d for d in plans[0].plan.claim.dependencies if d.role == "direct_object")
    assert [m.lemma for m in obj.argument.postmodifiers] == ["и", "кофе"]


def test_nothing_when_the_records_hold_neither(flags):
    assert _either_on_records(offered("Маша пьёт чай или кофе?"), held("Маша пьёт сок."),
                              GOAL) == ()


def test_a_record_that_differs_in_a_detail_is_no_yes(flags):
    assert _either_on_records(offered("Маша пьёт зелёный чай или кофе?"),
                              held("Маша пьёт чёрный чай."), GOAL) == ()
