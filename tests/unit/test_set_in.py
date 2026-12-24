"""A bare answer is read together with the question it answers."""

from __future__ import annotations

import pytest

from debilgi.language.set_in import set_in, set_in_reason


@pytest.mark.parametrize("asked, told, line", [
    ("Когда приедет Глеб?", "Вчера.", "Вчера приедет Глеб."),
    ("Когда приедет Глеб?", "В мае", "Глеб приедет в мае."),
    ("Как зовут попугая?", "Кузя.", "Попугая зовут Кузя."),
    ("А сколько у Глеба собак?", "Две.", "У Глеба две собаки."),
    ("Сколько у Глеба собак?", "11", "У Глеба 11 собак."),
    ("Сколько у Глеба собак?", "21", "У Глеба 21 собака."),
])
def test_the_answer_stands_where_the_question_asked(asked, told, line):
    assert line in set_in(asked, told)


@pytest.mark.parametrize("asked", ["Глеб дома?", "Кто что ест?", "Если дождь, когда приедет Глеб?",
                                   "Привет! Когда приедет Глеб?", "Почему Глеб плачет?"])
def test_not_every_question_takes_one(asked):
    assert not list(set_in(asked, "Завтра."))


def test_a_reason_follows_what_it_is_of():
    assert set_in_reason("Почему Глеб плачет?", "Потому что он упал.") == (
        "Глеб плачет, потому что он упал.")
    assert set_in_reason("Почему Глеб плачет?", "Ладно.") is None
