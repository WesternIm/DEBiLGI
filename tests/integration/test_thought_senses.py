"""Senses (``DEBILGI_THOUGHT_SENSES``): a word whose uses share nothing falls apart into senses,
each known by the words that stand where it stands, found the way languages and their
dialects are. Nothing of it is written by hand."""

import pytest

from debilgi.language.semantic_graph import (
    moves_on_records,
    read_thoughts,
    sense_images,
    word_images,
    word_senses,
)

WORLD = (
    "Петя вставил ключ в замок.", "Оля повернула ключ в замке.",
    "Ваня вставил отмычку в замок.", "Катя повернула отмычку в замке.",
    "Дима вставил шпильку в замок.", "Лена повернула шпильку в замке.",
    "Отмычка ржавеет.", "Шпилька ржавеет.",
    "Ключ бьёт из земли.", "Ключ течёт в лесу.",
    "Родник бьёт из земли.", "Родник течёт в лесу.",
    "Ручей бьёт из земли.", "Ручей течёт в лесу.",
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
    door, spring = sorted(senses["ключ"], key=lambda sense: "родник" in sense.marks)
    assert {"отмычка", "шпилька"} <= set(door.marks) and spring.marks == ("родник", "ручей")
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


def test_off_the_word_is_one_image_and_its_two_senses_drown_each_other(flags):
    flags.delenv("DEBILGI_THOUGHT_SENSES", raising=False)
    assert ask("ключ замерзает?")[0] == "unknown"
    assert ask("ключ ржавеет?")[0] == "unknown"
