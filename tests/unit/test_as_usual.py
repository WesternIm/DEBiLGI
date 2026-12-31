"""What people say in pieces, and a deed told of as a thing."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.lost_doings import BY_TIES
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def _told(line: str) -> list[str]:
    return [" ".join([("не " if t.negated else "") + t.predicate.lemma, *(
        f"{d.role}:{d.argument.head.lemma}" for d in t.dependencies)])
        for t in read_thoughts(line, perspective="user")
        if BY_TIES not in t.evidence or t.clause_kind != "content"]  # (understood, not told)


@pytest.mark.parametrize("line, told", [
    ("Да, классная ))) люблю вязать", ["любить subject:ты action_complement:вязать"]),
    ("спасибо, щас чиню велосипед", ["чинить subject:ты manner:сейчас direct_object:велосипед"]),
    ("Я рисовал в школе плохо.", ["рисовать subject:ты location:школа manner:плохо"]),
    ("Хочу на море.", ["хотеть subject:ты action_complement:попасть location:море"]),
])
def test_a_piece_tells_by_itself(line, told) -> None:
    found = [set(x.split()) for x in _told(line)]
    assert found == [set(x.split()) for x in told]


@pytest.mark.parametrize("line", [
    "Купил бы билет - посмотрел матч",      # on a condition
    "если дождь, мы сидим дома, пьём чай",  # so is each piece after it
    "думаю, он дома, там тепло",            # an opinion
])
def test_what_hangs_on_another_piece_is_not_told(line) -> None:
    assert _told(line) == []


@pytest.mark.parametrize("line, told", [
    ("Курить вредно.", "быть subject:курить predicate_complement:вредный"),
    ("Полезно рано вставать.", "быть subject:рано вставать predicate_complement:полезный"),
    ("Мне трудно молчать.", None),
    ("Дача это хорошо.", "быть subject:дача predicate_complement:хороший"),
    ("Не курить полезно.", ""),
])
def test_a_deed_is_told_of_as_a_thing(line, told) -> None:
    found = _told(line)
    if told is None:
        assert len(found) == 1 and "молчать" in found[0]
    else:
        assert found == ([told] if told else [])


def test_off_a_line_is_read_whole_or_not_at_all(monkeypatch) -> None:
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert _told("Да, классная ))) люблю вязать") == [] and _told("Курить вредно.") == []
