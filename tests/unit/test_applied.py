"""What was told of a kind, or under a condition, taken to one case (``DEBILGI_THOUGHT_APPLY``)."""

import re

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import hedged, moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def answers(told, asked):
    facts = tuple(t for line in re.split(r"(?<=\.)\s+", told)
                  for t in read_thoughts(line, perspective="user"))
    question, = read_thoughts(asked, perspective="user")
    found = moves_on_records(question, facts, single=frozenset())
    return [realize_thought(hedged(t, (("наверное", 1),)))[0].text
            for kind, t in found if kind in {"answer", "guess", "conflict"}]


@pytest.mark.parametrize("told, asked, expected", [
    ("Каждый студент сдаёт экзамен. Марат студент.", "Марат сдаёт экзамен?",
     "Марат сдаёт экзамен."),
    ("Рыбы дышат жабрами. Карп это рыба.", "Чем дышит карп?", "Наверное, карп дышит жабрами."),
    ("Карп это рыба. Рыба это животное. Животные дышат.", "Карп дышит?",
     "Наверное, Карп дышит."),
    ("Птицы летают. Страус это птица. Страус не летает.", "Страус летает?", "Страус не летает."),
    ("Газы легче воды. Гелий это газ.", "Гелий легче воды?", "Наверное, Гелий легче воды."),
])
def test_what_is_told_of_a_kind_is_so_of_the_one(told, asked, expected):
    assert answers(told, asked) == [expected]


def test_the_nearer_kind_stands_before_the_farther_one():
    told = "Птицы летают. Пингвины не летают. Пингвин это птица. Гоша это пингвин."
    assert answers(told, "Гоша летает?") == ["Наверное, Гоша не летает."]


@pytest.mark.parametrize("told, asked", [
    ("Собаки съели котлету. Рекс собака.", "Рекс съел котлету?"),
    ("Собаки сейчас лают. Рекс собака.", "Рекс лает?"),
    ("Мои собаки спят. Рекс собака.", "Рекс спит?"),
    ("Рекс собака. Рекс любит сыр.", "Собаки любят сыр?"),
    ("Рыбы дышат жабрами. Дельфин не рыба.", "Дельфин дышит жабрами?"),
])
def test_what_says_nothing_of_the_one(told, asked):
    assert answers(told, asked) == []


@pytest.mark.parametrize("told, asked, expected", [
    ("Если идёт снег, Лена катается. Идёт снег.", "Лена катается?", "Лена катается."),
    ("Если не идёт дождь, Петя гуляет. Дождь не идёт.", "Петя гуляет?", "Петя гуляет."),
    ("Если сумма больше 1000 рублей, счёт подписывает директор. Сумма 5000 рублей.",
     "Кто подписывает счёт?", "Директор подписывает счёт."),
    ("Если рост ребёнка меньше 120 см, ребёнок не катается. Рост ребёнка 110 см.",
     "Ребёнок катается?", "Ребёнок не катается."),
    ("Если Саша болеет, Саша пьёт чай. Саша болеет. Если Саша пьёт чай, Маша варит кофе.",
     "Маша варит кофе?", "Маша варит кофе."),
    ("Если Вася старше Пети, Вася платит. Вася старше Коли. Коля старше Пети.", "Вася платит?",
     "Вася платит."),
    ("Тело тонет, если плотность тела больше плотности воды. Гвоздь это тело. "
     "Плотность гвоздя больше плотности воды.", "Гвоздь тонет?", "Наверное, гвоздь тонет."),
])
def test_a_condition_that_is_met_lets_go_of_what_hangs_on_it(told, asked, expected):
    assert answers(told, asked) == [expected]


@pytest.mark.parametrize("told, asked, expected", [
    ("Если идёт снег, Лена катается. Снег не идёт.", "Лена катается?",
     "Лена катается, если идёт снег."),
    ("Если сумма больше 1000 рублей, счёт подписывает директор. Сумма 1000 рублей.",
     "Директор подписывает счёт?", "Директор подписывает счёт, если сумма больше 1000 рублей."),
    ("Если вес посылки больше 20 кг, курьер берёт машину. Вес сумки 25 кг.",
     "Курьер берёт машину?", "Курьер берёт машину, если вес посылки больше 20 кг."),
])
def test_a_condition_not_met_says_no_more_than_itself(told, asked, expected):
    assert answers(told, asked) == [expected]


def test_the_last_number_told_counts():
    told = ("Если цена меньше 500 рублей, Даша покупает книгу. Цена 700 рублей. "
            "Цена 450 рублей.")
    assert answers(told, "Даша покупает книгу?") == ["Даша покупает книгу."]


def test_off_nothing_is_taken_over(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_APPLY", "0")
    assert answers("Каждый студент сдаёт экзамен. Марат студент.", "Марат сдаёт экзамен?") == []


def test_a_form_that_is_seldom_something_else_is_the_doer():
    thought, = read_thoughts("Соли растворяются в воде.", perspective="other")
    assert {d.role: d.argument.head.lemma for d in thought.dependencies} == {
        "subject": "соль", "location": "вода"}


@pytest.mark.parametrize("asked, expected", [
    ("Вода кипит?", "Вода кипит."),
    ("Вода кипит при 130 градусах?", "Вода кипит при 130 градусах."),
    ("Вода кипит при 20 градусах?", "Вода кипит, если температура выше 100 градусов."),
])
def test_what_goes_on_at_so_much_is_a_condition(asked, expected):
    told = ("Вода кипит при температуре выше 100 градусов. Выше значит больше. "
            "Температура воды 120 градусов.")
    assert answers(told, asked) == [expected]


def test_a_name_no_dictionary_holds_needs_no_dash():
    told = "Пингвины плавают. Ковальски пингвин."
    assert answers(told, "Ковальски плавает?") == ["Наверное, Ковальски плавает."]
