"""A correction of the agent's own statement is taken and said back (``DEBILGI_THOUGHT_AMEND``)."""

from types import SimpleNamespace

import pytest

from debilgi.language.dialogue_learning import _amended
from debilgi.language.productive_nlg import identity_graph
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_INFERENCE", "DEBILGI_THOUGHT_ROLES",
                 "DEBILGI_THOUGHT_AMEND"):
        monkeypatch.setenv(name, "1")


def amended(said, reply):
    plan = {"claim": identity_graph(read_thoughts(said, perspective="self")[0])}
    context = SimpleNamespace(structure=analyze_structured_utterance(reply))
    return _amended(SimpleNamespace(event_id="e1"), context, plan, reply)


def test_the_correction_is_said_back():
    (proposal,) = amended("Ты живёшь в Омске.", "<@7> нет, я живу в Томске")
    claim = proposal.plan.claim
    assert claim.clause_kind == "statement" and not claim.negated
    assert {(d.role, d.argument.head.lemma) for d in claim.dependencies} >= {("subject", "ты")}
    assert any(d.argument.head.lemma == "томск" for d in claim.dependencies)
    assert proposal.operation == "accept_correction"


def test_a_no_about_something_else_is_not_a_correction():
    assert amended("Ты живёшь в Омске.", "нет, я про работу спрашивал вообще") == ()


def test_off(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_AMEND")
    assert amended("Ты живёшь в Омске.", "нет, я живу в Томске") == ()
