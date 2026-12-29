"""A line written wrong is weighed; a long one is read around what is put into it."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import loose_reading, parted
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def _read(line: str) -> list[tuple[bool, dict[str, str]]]:
    return [("guess" in t.evidence, {d.role: f"{d.argument.preposition or ''} "
             f"{d.argument.head.lemma}".strip() for d in t.dependencies}
             | {"doing": t.predicate.lemma}) for t in read_thoughts(line, perspective="user")]


@pytest.mark.parametrize("line, told", [
    ("пёс кость грызть", {"subject": "пёс", "direct_object": "кость", "doing": "грызть"}),
    ("коля сломал ветка", {"subject": "коля", "direct_object": "ветка", "doing": "сломать"}),
    ("вася пошол в школу", {"subject": "вася", "location": "в школа", "doing": "пойти"}),
    ("петя живёт омск", {"subject": "петя", "location": "в омск", "doing": "жить"}),
])
def test_the_signs_together_tell_who_is_who(line, told):
    assert _read(line) == [(True, told)]


@pytest.mark.parametrize("line", [
    "волк лиса поймать", "мать дочь любить",          # either may be the one
    "если коля сломать ветка", "коля сломал ветка?",   # not told as so
    "коля не сломал ветка", "коля хотел сломать ветка",
    "смотрите новый серия", "стол небо зелёный бежать",
])
def test_where_they_do_not_nothing_is_made_up(line):
    # (what is told of a part of it says what was left: «ветка» found no place)
    assert not [told for guess, told in _read(line) if guess and "unread" not in told]


def test_what_is_written_right_is_no_guess_however_odd():
    assert _read("Мышь съела кота.") == [
        (False, {"subject": "мышь", "direct_object": "кот", "doing": "съесть"})]


def test_with_no_book_nothing_is_weighed(monkeypatch, tmp_path):
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    assert loose_reading.read("пёс кость грызть", lambda put: (put,)) == ()


def test_the_order_of_words_is_only_what_the_book_counted(monkeypatch, tmp_path):
    """In a talk where who does it is told last, the same words tell the other thing."""
    side = {"subject": Counter({"after 1": 300, "before 0": 3}),
            "direct_object": Counter({"before 0": 300, "after 1": 3})}
    alike = {"alive": Counter({"animate": 300}), "form": Counter({"nominative": 300})}
    book = {"signs": {r: {**alike, "side": s} for r, s in side.items()}, "little": {},
            "things": {}, "where": {}, "words": {}, "slips": {},
            "doings": {"поймать": {"direct_object|subject": 100}}}
    (tmp_path / "book.roles.json").write_text(json.dumps(book), encoding="utf-8")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    put = []
    loose_reading.read("лиса поймать волк", lambda line: put.append(line) or ())
    assert put == ["лису поймал волк."]


@pytest.mark.parametrize("line", [
    "Сом, самая большая рыба нашей реки, живёт в реке.",
    "Сом, который любит тину, живёт в реке.",
    "Сом, достигающий пяти метров, живёт в реке.",
])
def test_read_around_what_is_put_in(line):
    assert [told for _, told in _read(line)][:1] == [
        {"subject": "сом", "location": "в река", "doing": "жить"}]


def test_a_piece_put_in_tells_of_its_own():
    """«который любит тину» is told of the сом too, and not lost."""
    assert {"subject": "сом", "direct_object": "тина", "doing": "любить"} in [
        told for _, told in _read("Сом, который любит тину, живёт в реке.")]


def test_a_condition_and_words_of_another_are_not_lost():
    under = read_thoughts("Если сом, самая большая рыба, уснёт, рыбак уйдёт.")
    assert all(any(d.role == "condition" for d in t.dependencies) for t in under)
    said = read_thoughts("Рыбак сказал, что сом, самая большая рыба, уснул.")
    assert said and said[0].predicate.lemma == "сказать"


def test_a_list_is_not_something_put_in():
    lines = []
    parted.through("Приехали Иван, Пётр, Семён и Фома.", lambda s: lines.append(s) or ())
    assert not any("Семён" in s and "Пётр" not in s for s in lines)
