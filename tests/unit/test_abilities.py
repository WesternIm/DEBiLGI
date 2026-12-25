"""What is asked of numbers shown is learned from requests with their answers."""

import pytest

from debilgi.reckoning import abilities


@pytest.mark.parametrize(("line", "said"), [
    ("Продолжи ряд: 1, 3, 5, 7", "1, 3, 5, 7, 9"),
    ("1, 3, 5, 7, ?", "1, 3, 5, 7, 9"),
    ("Какое число следующее: 2, 4, 8, 16?", "2, 4, 8, 16, 32"),
    ("1 3 5 7 ... Что дальше?", "1, 3, 5, 7, 9"),
    ("Какое следующее число в ряду 5, 10, 15, 20?", "5, 10, 15, 20, 25"),
    ("Продолжи ряд: 1, 2, 4, 16, 32", "1, 2, 4, 16, 32, ?"),  # no law is seen
    ("Посчитай сумму: 7, 8, 9", "7 + 8 + 9 = 24"),
    ("Назови самое маленькое: 9, 2, 5", "2"),
    ("Назови самое большое число: 5, 8, 2", "8"),
])
def test_an_ability_is_found_for_a_request_never_shown(line, said):
    assert abilities.answered(line) == said


@pytest.mark.parametrize("line", [
    "мне 5, брату 10, сестре 15", "в 2019, 2020 и 2021 жил в Омске", "мой номер 8 777 123",
    "Кто идёт на пары 2, 3, 4?", "Дальше живут дома 1, 3, 5", "2, 3, 5 этажи горели",
    "Сколько стоят тарифы 1, 2, 3?", "Какое число самое красивое: 3, 17, 8?", "Продолжи",
])
def test_numbers_in_talk_wake_nothing(line):
    assert abilities.answered(line) is None


def test_an_example_teaches_whatever_ability_gives_its_answer():
    """The words are made up: nothing about them stands in the code."""
    shown = [("Бумси: 2, 4, 6, 8", "10"), ("Бумси: 5, 6, 7", "8"), ("Кракси: 2, 4, 6, 8", "20"),
             ("Кракси: 1, 5, 3", "9"), ("Плюхи 4, 9, 2", "-"), ("Плюхи 7, 7, 1", "-")]
    known = abilities.learn(shown)
    assert known.asks_for(frozenset({"бумси"})) == "goes on"
    assert known.asks_for(frozenset({"кракси"})) == "whole"
    assert known.asks_for(frozenset({"плюхи"})) is None
    assert known.asks_for(frozenset({"шмякси"})) is None


def test_an_answer_no_ability_gives_teaches_nothing():
    assert not abilities.learn([("Бумси: 2, 4, 6", "77")]).many


def test_with_no_lesson_nothing_is_asked(monkeypatch, tmp_path):
    monkeypatch.setenv(abilities.ENV_LESSON, str(tmp_path / "none.txt"))
    assert abilities.answered("Продолжи ряд: 1, 3, 5, 7") is None


def test_what_is_shown_in_this_very_talk_is_used_at_once():
    talk = ["Бумси: 2, 4, 6, 8", "10", "теперь ясно?", "Бумси: 5, 6, 7", "8"]
    assert abilities.answered("Бумси: 10, 20, 30", talk) == "10, 20, 30, 40"
    assert abilities.answered("Бумси: 10, 20, 30", talk[:3]) is None
    assert abilities.answered("Бумси: 10, 20, 30") is None
