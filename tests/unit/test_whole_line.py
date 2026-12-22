"""The readings of a clause are weighed together: who does, what is done to, whose it is."""

import os

import pytest

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "ROLES", "READING", "WHOLE_LINE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _roles(line):
    (thought,) = read_thoughts(line, perspective="other")
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


@pytest.mark.parametrize("line, who, what", [
    ("Петрова проверила акт", "петрова", "акт"),
    ("Договор подписала Смирнова", "смирнова", "договор"),
    ("Орлова уволила Лебедева", "орлова", "лебедев"),
    ("Суп сварила мать", "мать", "суп"),
    ("Собаку сбил автобус", "автобус", "собака"),
    ("Кто варит суп?", "кто", "суп"),
    ("Кого убил Ильтериш?", "ильтериш", "кто"),
    ("Что пьёт лошадь?", "лошадь", "что"),
    ("Бухгалтер Омеги закрыл счёт", "бухгалтер", "счёт"),
])
def test_who_does_and_what_is_done_to(line, who, what):
    roles = _roles(line)
    assert (roles["subject"], roles["direct_object"]) == (who, what)


@pytest.mark.parametrize("line, word, lemma, case", [
    ("Орлов — директор Омеги", "омеги", "омега", "genitive"),
    ("Бумын сидел в Отюкене", "бумын", "бумын", "nominative"),
    ("Оплату не производят без подписи директора", "директора", "директор", "genitive"),
    ("видел котов?", "котов", "кот", "accusative"),
    ("фепы живут в норах", "фепы", "феп", "nominative"),
])
def test_a_form_is_read_as_its_line_needs(line, word, lemma, case):
    sentence = DEFAULT_MORPHOLOGY.analyze_sentence(line)
    reading = sentence.readings[[t.casefold() for t in sentence.tokens].index(word)]
    assert (reading.lemma, reading.case) == (lemma, case)


def test_a_womans_surname_is_said_in_its_own_forms():
    assert DEFAULT_MORPHOLOGY.inflect("петрова", case="accusative") == "петрову"
    assert DEFAULT_MORPHOLOGY.inflect("петрова", case="dative") == "петровой"


def test_off_each_word_is_read_by_itself(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_WHOLE_LINE", "0")
    assert read_thoughts("Петрова проверила акт", perspective="other") == ()
