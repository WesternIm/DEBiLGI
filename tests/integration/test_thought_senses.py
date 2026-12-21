"""Senses (``DEBILGI_THOUGHT_SENSES``): a word whose uses share nothing falls apart into senses,
each known by the words that stand where it stands, found the way languages and their
dialects are: not by the word's role alone, and only beyond chance. Nothing of it is written
by hand."""

import pytest

from debilgi.language.semantic_graph import (
    moves_on_records,
    read_thoughts,
    sense_images,
    word_images,
    word_senses,
)

WORLD = (
    "Петя вставил ключ в замок.", "Ключ открывает замок.",
    "Оля повернула ключ в замке.", "Ключ подходит к замку.",
    "Ваня вставил отмычку в замок.", "Отмычка открывает замок.",
    "Катя повернула отмычку в замке.", "Отмычка подходит к замку.",
    "Дима вставил шпильку в замок.", "Шпилька открывает замок.",
    "Лена повернула шпильку в замке.", "Шпилька подходит к замку.",
    "Отмычка ржавеет.", "Шпилька ржавеет.",
    "Ключ бьёт из земли.", "Петя нашёл ключ в лесу.",
    "Ключ течёт в лесу.", "Оля увидела ключ у дороги.",
    "Родник бьёт из земли.", "Ваня нашёл родник в лесу.",
    "Родник течёт в лесу.", "Катя увидела родник у дороги.",
    "Ручей бьёт из земли.", "Дима нашёл ручей в лесу.",
    "Ручей течёт в лесу.", "Лена увидела ручей у дороги.",
    "Родник замерзает.", "Ручей замерзает.",
)
# one sense, though drinking it and pouring it share no place
TEA = ("Петя пьёт чай утром.", "Оля наливает чай в кружку.",
       "Ваня пьёт чай утром.", "Катя наливает чай в кружку.")

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
          "CONCEPTS", "IMAGE")


@pytest.fixture
def flags(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    return monkeypatch


def facts(lines=WORLD):
    return tuple(t for line in lines for t in read_thoughts(line, perspective="other"))


def ask(question):
    return moves_on_records(read_thoughts(question, perspective="other")[0], facts())[0]


def test_a_word_of_two_senses_falls_apart_and_a_word_of_one_does_not(flags):
    senses = word_senses(facts((*WORLD, *TEA)))
    assert set(senses) == {"ключ"}
    assert {sense.marks for sense in senses["ключ"]} == {("отмычка", "шпилька"),
                                                        ("родник", "ручей")}
    images = sense_images(facts())
    assert "ключ" not in images and {"ключ#1", "ключ#2"} <= set(images)
    assert "ключ" in word_images(facts())


def test_what_is_carried_comes_from_the_sense_the_question_is_in(flags):
    flags.setenv("DEBILGI_THOUGHT_SENSES", "1")
    kind, guess = ask("ключ замерзает?")
    assert kind == "guess"
    assert {e for e in guess.evidence if e.startswith("carried_from:")} == {
        "carried_from:родник", "carried_from:ручей"}
    kind, guess = ask("ключ ржавеет?")
    assert kind == "guess"
    assert {e for e in guess.evidence if e.startswith("carried_from:")} == {
        "carried_from:отмычка", "carried_from:шпилька"}


def test_off_the_word_is_one_image_and_the_lock_sense_is_drowned(flags):
    flags.delenv("DEBILGI_THOUGHT_SENSES", raising=False)
    assert ask("ключ ржавеет?")[0] == "unknown"
