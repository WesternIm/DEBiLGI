"""Each word of a line nobody can read whole finds the doing it belongs to."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import by_places
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def told(line):
    return {(t.predicate.lemma, d.role, d.argument.head.lemma)
            for t in read_thoughts(line, perspective="other") for d in t.dependencies}


def test_two_doings_of_a_long_line_each_have_their_own():
    line = ("Когда ремонт наконец закончился, соседи с третьего этажа подарили бабушке кота, "
            "хотя аллергия у неё была с детства.")
    assert ("подарить", "subject", "сосед") in told(line)
    assert ("подарить", "direct_object", "кот") in told(line)


def test_it_is_a_guess_and_says_what_was_left():
    by_piece = [t for t in read_thoughts(
        "Самолёт, кхм, летит быстрее вертолёта, прикинь, ваще без остановок.")
        if by_places.PLACES in t.evidence]
    assert all("guess" in t.evidence for t in by_piece)


@pytest.mark.parametrize("line", [
    "Комар делает 500 — 600 взмахов.",      # a number is no trifle
    "если дождь, мы пьём чай",              # it hangs on another piece
    "думаю, он дома, там тепло",            # «он» does not «думаю»
])
def test_what_would_change_the_meaning_is_not_told(line):
    assert not [t for t in read_thoughts(line) if by_places.PLACES in t.evidence and (
        t.clause_kind == "statement") and t.predicate.lemma in {"делать", "пить", "думать"}]


def test_with_no_book_nothing_finds_a_place(monkeypatch):
    monkeypatch.setattr(by_places, "weights", dict)
    assert not by_places.placed(by_places.seen("Вася купил хлеб."))
