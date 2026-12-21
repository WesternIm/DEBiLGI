"""Trust in guessed wordings counts only what shows (``DEBILGI_THOUGHT_GUESSES``)."""

from debilgi.experience.meaning_intents import guess_tally

SEEN = ["answered", "guess_not_understood", "conversation_continued", "evaded",
        "explicit_rejection", "question_answer"]


def test_off_everything_but_a_puzzle_counts_as_understood(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_GUESSES", raising=False)
    assert guess_tally(SEEN) == (5, 1)


def test_on_going_on_shows_nothing(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_GUESSES", "1")
    assert guess_tally(SEEN) == (3, 1)
