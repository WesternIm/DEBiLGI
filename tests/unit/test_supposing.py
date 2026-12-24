"""What may be so and nobody told: from enough cases, never against one, made anew each time."""

from __future__ import annotations

from dataclasses import replace

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import own_word
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.supposing import not_all, suppose


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def supposed(question: str, *lines: str):
    known = [t for line in lines for t in read_thoughts(line, perspective="user")]
    return suppose(read_thoughts(question, perspective="user")[0], known)


DOCTORS = ("Олег врач.", "Иван врач.", "Глеб врач.", "Марат врач.")


def test_what_was_so_in_every_case_may_be_so_again():
    found = supposed("Марат любит чай?", *DOCTORS, "Олег любит чай.", "Иван любит чай.",
                     "Глеб любит чай.")
    assert not found.thought.negated and len(found.cases) == 3
    assert own_word.way_of(found.thought.evidence) == own_word.SUPPOSED
    assert "guess" in found.thought.evidence
    found = supposed("Марат любит чай?", *DOCTORS, "Олег не любит чай.", "Иван не любит чай.",
                     "Глеб не любит чай.")
    assert found.thought.negated


def test_what_is_asked_for_is_found_by_what_goes_with_it():
    found = supposed("Что пьёт Егор?", "Олег живёт в Омске.", "Иван живёт в Омске.",
                     "Глеб живёт в Омске.", "Егор живёт в Омске.", "Рома живёт в Туле.",
                     "Олег пьёт чай.", "Иван пьёт чай.", "Глеб пьёт чай.", "Рома пьёт кофе.")
    assert {d.role: d.argument.head.lemma for d in found.thought.dependencies} == {
        "subject": "егор", "direct_object": "чай"}


@pytest.mark.parametrize("question, lines", [
    # two cases are too few
    ("Марат любит чай?", (*DOCTORS, "Олег любит чай.", "Иван любит чай.")),
    # one case is against it
    ("Марат любит чай?", (*DOCTORS, "Олег любит чай.", "Иван любит чай.", "Глеб не любит чай.")),
    # nothing in common with them
    ("Марат любит чай?", (*DOCTORS[:3], "Марат моряк.", "Олег любит чай.", "Иван любит чай.",
                          "Глеб любит чай.")),
    # the others like it as often: being a doctor tells nothing of it
    ("Марат любит чай?", (*DOCTORS, "Олег любит чай.", "Иван любит чай.", "Глеб любит чай.",
                          "Рома моряк.", "Рома любит чай.", "Павел моряк.", "Павел любит чай.",
                          "Денис моряк.", "Денис любит чай.")),
    # one lives in one place, and it was told where
    ("Марат живёт в Омске?", (*DOCTORS, "Олег живёт в Омске.", "Иван живёт в Омске.",
                              "Глеб живёт в Омске.", "Марат живёт в Туле.")),
])
def test_nothing_is_supposed_where_nothing_speaks_for_it(question, lines):
    assert supposed(question, *lines) is None


def test_it_is_never_said_for_a_fact_however_often_it_came_so():
    record = {own_word.SUPPOSED: (40, 0, 0), own_word.CARRIED: (40, 0, 0)}
    assert own_word.is_sure(own_word.CARRIED, True, record)
    assert not own_word.is_sure(own_word.SUPPOSED, True, record)


def test_what_was_told_a_while_ago_is_a_case_and_what_only_followed_is_none():
    lines = (*DOCTORS, "Олег любит чай.", "Иван любит чай.", "Глеб любит чай.")
    known = [t for line in lines for t in read_thoughts(line, perspective="user")]
    question = read_thoughts("Марат любит чай?", perspective="user")[0]
    faded = [replace(t, evidence=(*t.evidence, "guess", "told_long_ago")) for t in known]
    assert len(suppose(question, faded).cases) == 3
    assert suppose(question, [replace(t, evidence=(*t.evidence, "guess")) for t in known]) is None


@pytest.mark.parametrize("question", ["Врачи любят чай?", "Все врачи любят чай?"])
def test_a_whole_kind_is_supposed_of_by_those_of_it(question):
    likes = ("Олег любит чай.", "Иван любит чай.", "Глеб любит чай.")
    assert len(supposed(question, *DOCTORS, *likes).cases) == 3
    assert supposed(question, *DOCTORS, *likes, "Марат не любит чай.") is None
    assert supposed("Моряки любят чай?", *DOCTORS, *likes) is None


def test_one_case_against_settles_that_not_all_do():
    known = [t for line in (*DOCTORS, "Олег любит чай.", "Рома моряк.", "Рома не любит чай.")
             for t in read_thoughts(line, perspective="user")]
    question = read_thoughts("Все врачи любят чай?", perspective="user")[0]
    assert not_all(question, known) is None  # he is no doctor
    known += read_thoughts("Марат не любит чай.", perspective="user")
    told, kind = not_all(question, known)
    assert told.negated and not kind.negated
    assert not_all(read_thoughts("Врачи любят чай?", perspective="user")[0], known) is None
