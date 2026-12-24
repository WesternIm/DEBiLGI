"""How a line is written, apart from what it says."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import writing
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


@pytest.mark.parametrize("line, plain", [
    ("к.о.т. с.п.и.т.", "кот спит"),
    ("к о р о в а   и д ё т", "корова идёт"),
    ("к-о-т спит", "кот спит"),
    ("кopoвa идёт", "корова идёт"),
    ("бaбyшкa, kak дeлa", "бабушка, как дела"),
    ("к0р0в@ пр0п@л@", "корова пропала"),
    ("кукурурузу купил", "кукурузу купил"),
])
def test_odd_writing_is_put_as_usual(line, plain) -> None:
    assert writing.plain(line) == plain


@pytest.mark.parametrize("line", [
    "3 кота и 2,5 кг мяса", "т.е. так, и т.д.", "купил iPhone за 500$", "приду в 10:30",
    "https://example.com/a-b", "мой ник Dark777", "Привет, как дела?", "мама мыла раму",
    "она из NY", "фепы мируют дрюки", "10км бегу", "и/или", "м.б. завтра", "а - б - в",
])
def test_what_is_written_as_everyone_does_is_left(line) -> None:
    assert writing.plain(line) == line


def test_what_looks_like_what_was_seen_and_not_listed() -> None:
    looks = writing._looks()
    assert looks["3"]["з"] > 0.8 and looks["6"]["б"] > 0.7 and looks["M"]["м"] == 1.0
    assert "ж" not in looks["3"]


@pytest.mark.parametrize("line, told", [
    ("повр варит кашу", {"subject": "повар", "direct_object": "каша"}),
    ("ключи лежт на столе", None),
])
def test_a_slip_put_right_is_a_guess(line, told) -> None:
    put = [w for _, w in writing.meant(line)]
    assert put
    if told:
        meant = writing.as_asked(read_thoughts("Что варит повар?")[0], read_thoughts(line)[0])
        assert {d.role: d.argument.head.lemma for d in meant.dependencies} == told


def test_a_name_with_signs_in_it_is_one_name() -> None:
    (told,) = read_thoughts("Meg@Tr0n живёт в Москве.")
    assert {d.role: d.argument.head.surface for d in told.dependencies}["subject"] == "Meg@Tr0n"
    assert writing.names_as_words("пиши на a@b.ru")[1] == {}


@pytest.mark.parametrize("word, laughs", [
    ("вхахахазазх", True), ("wkwkwk", True), ("пхпхпх", True), ("jajaja", True),
    ("дадада", False), ("нененене", False), ("ананас", False), ("ыыыыы", False),
])
def test_laughter_is_known_by_its_form(word, laughs) -> None:
    assert writing.laughter(word) is laughs


def test_off_a_line_is_as_it_was_written(monkeypatch) -> None:
    from debilgi.discord.replies import _in_plain_writing

    assert _in_plain_writing("к.о.т. с.п.и.т.") == "кот спит"
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert _in_plain_writing("к.о.т. с.п.и.т.") == "к.о.т. с.п.и.т."


def test_what_is_read_without_a_guess_goes_before_one() -> None:
    (asked,) = read_thoughts("Сколько тенге заплатил Игорь?")
    assert "guess" not in asked.evidence
