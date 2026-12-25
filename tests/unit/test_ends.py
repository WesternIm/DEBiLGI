"""The ends of a told row, its middle, and what stands between two."""

import random

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import ends


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("told, asked, answer", [
    ("Стул левее стола. Стол левее шкафа.", "Что между стулом и шкафом?",
     "Стол между стулом и шкафом."),
    ("Школа севернее парка. Парк севернее рынка.", "Что южнее всего?", "Рынок южнее всего."),
    ("Книга лежит на тетради. Тетрадь лежит на журнале.", "Что внизу?", "Журнал внизу."),
    ("Дима стоит перед Олей. Оля стоит перед Марком.", "Кто стоит последний?",
     "Марк стоит последний."),
    ("Дима стоит за Олей. Саша стоит за Димой. Коля стоит за Сашей.",
     "Кто стоит между Олей и Колей?", "Дима и Саша."),
    ("Маленький домик левее большого домика. Большой домик левее башни.", "Что левее всего?",
     "Маленький домик левее всего."),
    ("Стул левее стола. Лампа левее стола.", "Что левее всего?", None),  # which, was not told
    ("Стул левее стола. Лампа левее стола.", "Что правее всего?", "Стол правее всего."),
    ("Маша ростом выше чем Катя. Катя выше Оли.", "Кто выше всех?", None),  # half understood
    ("Вася съел суп.", "Кто последний?", None),
])
def test_who_stands_there(told, asked, answer):
    assert ends.answered(asked, [told]) == answer


def test_a_row_told_in_any_order():
    picked = random.Random(5)
    for _ in range(12):
        row = picked.sample(["стул", "стол", "шкаф", "диван", "ковёр", "сундук"], 4)
        of = {"стул": "стула", "стол": "стола", "шкаф": "шкафа", "диван": "дивана",
              "ковёр": "ковра", "сундук": "сундука"}
        lines = [f"{a.capitalize()} левее {of[b]}." for a, b in zip(row, row[1:], strict=False)]
        picked.shuffle(lines)
        assert ends.answered("Что левее всего?", lines) == f"{row[0].capitalize()} левее всего."
        assert ends.answered("Что правее всего?", lines) == f"{row[-1].capitalize()} правее всего."


def test_no_lesson_no_answer(monkeypatch, tmp_path):
    monkeypatch.setenv(ends.ENV_LESSON, str(tmp_path / "none.txt"))
    assert ends.answered("Что внизу?", ["Лампа выше стола."]) is None


def test_where_a_thing_is_by_another():
    assert ends.answered("Где аптека?", ["Аптека находится севернее парка."]) == (
        "Аптека находится севернее парка.")
    assert ends.answered("Где стул?", ["Стул стоит левее шкафа.", "Стул в комнате."]) is None
    assert ends.answered("Где Петя?", ["Петя выше Васи."]) is None
