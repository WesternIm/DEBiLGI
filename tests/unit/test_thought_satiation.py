"""(``DEBILGI_THOUGHT_SATIATION``) Tired of a way of saying a thing, the agent turns to another
way people used, never to a wording people never used so (a word-island guess)."""

from debilgi.language.arbitration import ArbitrationProfile, ResponseArbitrator, ResponseCandidate


def _candidate(text, guess=False, confidence=0.8):
    return ResponseCandidate.create(
        event_id="event:one", source="learned_dialogue_structure", renderer="r", text=text,
        speech_act="brief_statement", source_confidence=confidence,
        metadata={"communicative_status": "express_limit", "locally_composed": True,
                  "reverse_check": {"island_guess": guess}})


def _decide(*candidates):
    return ResponseArbitrator(minimum_score=-10.0).decide(
        event_id="event:one", prompt="а ты ел пиццу?", focus_concepts=("пицца",),
        candidates=candidates, recent_replies=("Я не знаю, спал ли я.",),
        profile=ArbitrationProfile.baseline(1))


def test_tiredness_does_not_pick_a_wording_people_never_used(monkeypatch):
    # the tired wording is otherwise the better one
    tired = _candidate("Я не знаю, ел ли я пиццу.", confidence=0.95)
    guess = _candidate("Я не знаю ответа на этот вопрос.", guess=True, confidence=0.5)
    monkeypatch.delenv("DEBILGI_THOUGHT_SATIATION", raising=False)
    assert _decide(tired, guess).winner.text == guess.text
    monkeypatch.setenv("DEBILGI_THOUGHT_SATIATION", "1")
    assert _decide(tired, guess).winner.text == tired.text


def test_tired_it_still_turns_to_another_attested_way(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_SATIATION", "1")
    tired = _candidate("Я не знаю, ел ли я пиццу.")
    other = _candidate("Я не знаю ответа на этот вопрос.")
    assert _decide(tired, other).winner.text == other.text
