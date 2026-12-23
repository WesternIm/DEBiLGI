"""Who is the most of all, and things that change together (``DEBILGI_THOUGHT_SCALES``)."""

import re

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.scales import told_to
from debilgi.language.semantic_graph import hedged, moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def said(line):
    return [realize_thought(t)[0].text for t in read_thoughts(line, perspective="other")]


def moves(told, asked):
    facts = tuple(t for line in re.split(r"(?<=\.)\s+", told)
                  for t in read_thoughts(line, perspective="user"))
    question, = read_thoughts(asked, perspective="user")
    return [(kind, realize_thought(hedged(t, (("наверное", 3),)) if kind == "guess" else t)[
                0].text.removeprefix("Наверное, "))
            for kind, t in moves_on_records(question, facts, single=frozenset())
            if kind in {"answer", "guess", "conflict"}]


@pytest.mark.parametrize("told, asked, expected", [
    ("Аня самая высокая.", "Кто самый высокий?", ("answer", "Аня самая высокая.")),
    ("Аня самая высокая.", "Кто выше всех?", ("answer", "Аня выше всех.")),
    ("Аня самая высокая.", "Оля выше Ани?", ("guess", "Оля не выше Ани.")),
    ("Лиза самая младшая.", "Катя самая младшая?", ("answer", "Катя не самая младшая.")),
    ("Эверест самая высокая гора.", "Какая гора самая высокая?",
     ("answer", "Эверест самый высокий.")),
    ("Аня самая высокая. Оля самая высокая.", "Кто самый высокий?",
     ("answer", "Оля самая высокая.")),
])
def test_who_is_told_to_be_over_all(told, asked, expected):
    assert moves(told, asked) == [expected]


@pytest.mark.parametrize("told, asked", [
    ("Аня самая высокая в классе.", "Кто самый высокий?"),
    ("Аня самая высокая в классе.", "Аня выше Оли?"),
    ("Вася самый сильный.", "Кто самый умный?"),
])
def test_over_all_of_a_class_or_in_another_way_says_nothing(told, asked):
    assert moves(told, asked) == []


@pytest.mark.parametrize("line", [
    "Чем больше масса, тем больше сила.",
    "Чем быстрее едет машина, тем длиннее тормозной путь.",
    "Чем больше света, тем лучше рост.",
    "Снега стало больше.",
    "Дети стали умнее.",
])
def test_such_a_line_is_read_and_said(line):
    assert said(line) == [line]


LAW = "Чем больше масса, тем больше сила."
OHM = "Чем больше сопротивление, тем меньше ток."


@pytest.mark.parametrize("told, asked, expected", [
    (LAW, "От чего зависит сила?", ("answer", "Сила зависит от массы.")),
    (LAW, "Как сила зависит от массы?", ("answer", LAW)),
    (f"{LAW} Масса стала больше.", "Сила стала больше?", ("guess", "сила стала больше.")),
    (f"{LAW} Масса стала меньше.", "Сила стала больше?", ("guess", "сила стала меньше.")),
    (f"{OHM} Сопротивление увеличилось.", "Ток увеличился?", ("guess", "ток стал меньше.")),
    (f"{OHM} Сопротивление уменьшилось.", "Что стало с током?", ("guess", "ток стал больше.")),
    ("Чем больше давление, тем меньше объём. Чем меньше объём, тем выше плотность. "
     "Давление стало больше.", "Плотность стала выше?", ("guess", "плотность стала выше.")),
    ("Вода стала теплее.", "Что стало с водой?", ("answer", "Вода стала теплее.")),
])
def test_what_hangs_on_what_changed_has_changed(told, asked, expected):
    assert moves(told, asked) == [expected]


@pytest.mark.parametrize("told, asked", [
    (f"{LAW} Сила стала больше.", "Масса стала больше?"),  # it may have another cause
    (f"{LAW} Скорость стала больше.", "Сила стала больше?"),
    (f"{LAW} Масса не стала больше.", "Сила стала больше?"),
    (LAW, "Сила стала больше?"),
    (LAW, "Масса зависит от силы?"),
    ("Чем больше груз, тем меньше скорость. Чем больше ветер, тем больше скорость. "
     "Груз стал больше. Ветер стал больше.", "Что стало со скоростью?"),  # they pull apart
])
def test_what_does_not_follow_is_not_said(told, asked):
    assert moves(told, asked) == []


def test_one_pair_is_no_answer_to_who_is_the_most():
    class Claim:
        def __init__(self, line):
            self.thought, = read_thoughts(line, perspective="user")

    assert told_to("Кто самый высокий?", [Claim("Оля выше Кати.")]) == ()


def test_off_nothing_of_it_is_read(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_SCALES", "0")
    assert said(LAW) != [LAW]


def test_a_word_that_is_mostly_another_is_itself_where_it_grows():
    assert [t.dependencies[0].argument.head.lemma for t in read_thoughts(
        "Ток увеличился?", perspective="other")] == ["ток"]
