"""A doing the reading lost is found again by the ties of the line."""
import pytest

from debilgi.config import THOUGHT_EXPERIMENTS, THOUGHT_FLAGS
from debilgi.language import lost_doings
from debilgi.language.lost_doings import BY_TIES, found_again
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def with_thoughts(monkeypatch):
    for flag in {*THOUGHT_FLAGS} - {*THOUGHT_EXPERIMENTS}:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_the_lost_doing_comes_with_those_who_hang_on_it():
    asked = []

    def read(said):
        asked.append(said)
        return read_thoughts(said)

    line = "Соседка потеряет ключ, и открыть дверь будет невозможно."
    found = found_again(line, (), read)
    assert "Соседка потеряет ключ" in asked
    lost = next(t for t in found if t.predicate.lemma == "потерять")
    assert BY_TIES in lost.evidence
    assert {d.role: d.argument.head.lemma for d in lost.dependencies} == {
        "subject": "соседка", "direct_object": "ключ"}


def test_a_line_with_nothing_lost_is_left_as_it_was():
    line = "Вася читает книгу."
    found = read_thoughts(line)
    assert found and found_again(line, found, lambda said: 1 / 0) is found


def test_no_more_than_a_few_are_looked_for():
    assert lost_doings._MOST <= 4


def test_reading_has_them_by_its_own_switch(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOST_DOINGS", "0")
    line = ("Директор школы предложил Марату вести кружок по шахматам, "
            "а потом встречать гостей у ворот.")
    assert not any(BY_TIES in t.evidence for t in read_thoughts(line))
    monkeypatch.setenv("DEBILGI_THOUGHT_LOST_DOINGS", "1")
    assert any(BY_TIES in t.evidence for t in read_thoughts(line))


def test_what_was_not_read_of_it_is_not_hidden():
    def read(said):
        return read_thoughts(said) if said == "Письмо принесло радость" else ()

    found = found_again("Письмо вдруг принесло радость в доме за рекой.", (), read)
    assert found and any(d.role == "unread" for d in found[0].dependencies)


def test_what_would_be_so_is_not_told_as_so():
    line = "Если Тимур поёт в хоре, то Марат спит дома."
    assert all(t.clause_kind == "content" for t in found_again(line, (), read_thoughts))


def test_what_hangs_on_another_doing_is_no_fact():
    line = "Директор школы предложил Марату исполнять старые песни на сцене."
    found = found_again(line, (), read_thoughts)
    assert all(t.clause_kind == "content" for t in found if t.predicate.lemma == "исполнять")
