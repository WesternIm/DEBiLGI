"""A line no careful reading takes is still understood by its ties, and it is only a guess."""

import pytest

from debilgi.language import named_ties
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture
def ties(monkeypatch):
    from debilgi.config import apply_thought_profile

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    monkeypatch.setenv("DEBILGI_THOUGHT_FROM_TIES", "1")
    apply_thought_profile()


def test_a_tie_has_its_name():
    line, ties = named_ties.named("Завод построил инженер Иванов в 1989 году.")
    at = {word: i for i, word in enumerate(line.low)}
    assert ties[at["построил"]][0] < 0
    assert ties[at["инженер"]] == (at["построил"], "nsubj")


@pytest.mark.parametrize(("line", "doing", "places"), [
    ("Построена в 1912 году купцом Савельевым.", "построить", {"time"}),
    ("Открылась в 1914 году на берегу реки.", "открыться", {"time", "location"})])
def test_a_line_with_no_doer_is_understood(ties, line, doing, places):
    assert any(t.predicate.lemma == doing and places <= {d.role for d in t.dependencies}
               for t in read_thoughts(line, guessed=True))


def test_a_guess_is_given_only_to_who_asks_for_it(ties):
    line = "Построена в 1912 году купцом Савельевым."
    plain, guessed = read_thoughts(line), read_thoughts(line, guessed=True)
    assert len(guessed) > len(plain)


def test_off_nobody_guesses(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_FROM_TIES", raising=False)
    line = "Построена в 1912 году купцом Савельевым."
    assert read_thoughts(line, guessed=True) == read_thoughts(line)
