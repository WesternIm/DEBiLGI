import pytest

from debilgi.language.arbitration import ArbitrationProfile, ResponseArbitrator, ResponseCandidate
from debilgi.language.response_requirements import requirement_rejection, response_requirement


@pytest.mark.parametrize("prompt", [
    "Почему дерево упало?", "А почему так считаешь?",
    "Ну типо почему ты так себя представляешь",
])
def test_reason_goal_survives_discourse_prefixes(prompt):
    assert response_requirement(prompt) == "explain_reason"


@pytest.mark.parametrize("source", ["semantic_reasoning", "recovery", "dialogue_move"])
def test_high_confidence_cannot_replace_a_reason_with_a_polarity(source):
    candidate = ResponseCandidate.create(
        event_id="one", source=source, renderer="test", text="Нет, я не представляю себя.",
        speech_act="question", source_confidence=1.0,
        metadata={"truth_grounding": 1.0, "semantic_frame_fit": 1.0},
    )
    decision = ResponseArbitrator(minimum_score=0.0).decide(
        event_id="one", prompt="Ну типо почему ты так себя представляешь",
        focus_concepts=(), candidates=(candidate,), recent_replies=(),
        profile=ArbitrationProfile.baseline(1),
    )
    assert decision.winner is None
    assert "reason_required_not_polarity_or_word_meaning" in decision.scores[0].rejection_reasons


def test_explanation_requires_evidence_or_an_explicit_knowledge_gap():
    prompt = "Почему дерево упало?"
    assert requirement_rejection(prompt, {"answer_slot": "почему"}) is not None
    assert requirement_rejection(prompt, {
        "causal_direction": "cause", "causal_path": ("storm->tree_fall",),
    }) is None
    assert requirement_rejection(prompt, {"unresolved_requirement": "explain_reason"}) is None


def test_a_free_mode_label_alone_does_not_bypass_the_reason_requirement():
    assert requirement_rejection("Почему дерево упало?", {
        "response_decision": {"mode": "free_form"}, "reaction_meaning": "express_limit",
    }, text="не знаю") == "reason_required_not_polarity_or_word_meaning"
