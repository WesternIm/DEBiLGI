"""What was said of someone is kept to its last word: no «поля делятся.» with nothing after it."""

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def thinking(monkeypatch):
    import os

    from debilgi.config import apply_thought_profile

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    kept = dict(os.environ)
    apply_thought_profile()
    yield
    os.environ.clear()  # (the switches turned on here are not left for the tests after)
    os.environ.update(kept)


def told(line: str) -> list[str]:
    return [found[0].text for t in read_thoughts(line) if (found := realize_thought(t))]


@pytest.mark.parametrize("line", [
    "Яблоки делятся на красные, зелёные и жёлтые.",
    "Такая вода называется кипячёной.",
    "Бригада состоит из 2-3 рабочих.",
    "Дом состоит из 4-х этажей.",
    "Вася купил большую и красную машину.",
])
def test_nothing_is_lost(line):
    assert told(line) == [line]


def test_both_doings_have_their_doer_and_their_thing():
    said = told("В 1880 году учитель сельской школы Кротов написал и издал книгу.")
    assert len(said) == 2 and all("Кротов" in s and "книгу" in s for s in said)


def test_a_thing_named_after_a_quality_is_no_quality_of_the_doer():
    from debilgi.language.unread_parts import UNREAD

    found = read_thoughts("Дом был построен хорошими людьми.")
    assert not any(d.role == "predicate_complement" and "хорошими" in d.argument.head.surface
                   for t in found for d in t.dependencies if d.role != UNREAD)
