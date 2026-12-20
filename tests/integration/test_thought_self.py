"""(``DEBILGI_THOUGHT_SELF``) The agent holds no ready view of itself: a question about it is
answered on what it itself said before, as one about anyone on their records, and with nothing
there it does not know."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance


@pytest.fixture
def self_on(monkeypatch):
    for flag in ("LANGUAGE", "INFERENCE", "SELF"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def _turn(text, n):
    claim = read_thoughts(text, perspective="other")[0]
    return {"receipt_id": f"receipt:2:{n}", "text": text, "claim": asdict(claim), "basis": {},
            "sent_at": f"2026-12-20T1{n}:00:00", "intention_id": f"i{n}"}


def _answer(question, history):
    from debilgi.language.dialogue_learning import DialogueStructureLearning as DialogueLearning
    from debilgi.language.productive_nlg import realize_thought

    structure = analyze_structured_utterance(question)
    asked = read_thoughts(question, perspective="user")[0]
    plans = DialogueLearning._answer_on_own_record(
        None, None, SimpleNamespace(structure=structure), asked, history)
    return [realize_thought(p.plan.claim, limit=1)[0].text for p in plans]


def test_a_question_about_the_agent_is_answered_on_its_own_word(self_on):
    history = [_turn("Я люблю собак.", 1), _turn("Я живу в Алматы.", 2)]
    assert _answer("что ты любишь?", history) == ["Я люблю собак."]


def test_with_nothing_said_of_itself_it_does_not_know(self_on):
    assert _answer("что ты любишь?", [_turn("Ты любишь кошек.", 1)]) == []
    assert _answer("что ты любишь?", []) == []


def test_no_ready_view_of_itself(self_on):
    from debilgi.language.self_state_reasoning import analyze_self_state, reason_about_self_state

    frame = analyze_self_state(analyze_structured_utterance("Что ты чувствуешь?"))
    result = reason_about_self_state(frame, SimpleNamespace(
        known_terms=(), sufficient=True))
    assert result.thought is None and "self_not_observed" in result.evidence


def test_where_it_lives_is_also_its_own_word(self_on):
    history = [_turn("Я люблю собак.", 1), _turn("Я живу в Алматы.", 2)]
    assert _answer("где ты живёшь?", history) == ["Я живу в Алматы."]
