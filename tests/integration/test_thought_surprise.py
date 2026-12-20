"""(``DEBILGI_THOUGHT_SURPRISE``) Each guess the agent said is an expectation: what the person
says after it confirms or refutes it (a surprise), and a way of guessing more often wrong than
right with this person is no longer said as a guess."""

from debilgi.language.dialogue_learning import _guess_way
from debilgi.language.generative_planner import guess_outcomes, guess_trust
from debilgi.language.semantic_graph import extract_meanings


def _thought(line):
    return next(t for r in extract_meanings(line, "e") for t in r.conclusions)


def test_what_the_person_says_after_a_guess_confirms_or_refutes_it():
    guessed = _thought("кепы синеют")
    said = [("2026-12-20T11:00:00", _thought("кепы не синеют"))]
    record = guess_outcomes([("2026-12-20T10:00:00", "carried", guessed)], said)
    assert dict(record)["carried"] == (0, 1, 0)
    said = [("2026-12-20T11:00:00", _thought("кепы синеют"))]
    record = guess_outcomes([("2026-12-20T10:00:00", "carried", guessed)], said)
    assert dict(record)["carried"] == (1, 0, 0)
    # said before the guess, or of another thing: not an answer to it
    said = [("2026-12-20T09:00:00", _thought("кепы не синеют")),
            ("2026-12-20T11:00:00", _thought("гуки не синеют"))]
    record = guess_outcomes([("2026-12-20T10:00:00", "carried", guessed)], said)
    assert dict(record)["carried"] == (0, 0, 1)


def test_trust_in_a_way_of_guessing_moves_with_its_own_record():
    assert guess_trust((), "carried") == 0.5
    assert guess_trust((("carried", (0, 2, 0)),), "carried") < 0.5
    assert guess_trust((("carried", (2, 1, 0)),), "carried") > 0.5
    # not known yet counts for nothing
    assert guess_trust((("carried", (0, 0, 5)),), "carried") == 0.5
    # one way's record says nothing of another
    assert guess_trust((("carried", (0, 3, 0)),), "supposed") == 0.5


def test_only_a_turn_that_said_a_guess_is_an_expectation():
    assert _guess_way({"claim": {"evidence": ["carried_from:феп"]}})[0] == "carried"
    assert _guess_way({"deliberation": {"what_if": {"check": {"effect": {}}}}})[0] == "supposed"
    assert _guess_way({"claim": {"evidence": ["learned_cause"]}}) is None
