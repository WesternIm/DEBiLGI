"""«Взяли ли крепость?»: the line is found, and it is seen whether just that is denied there."""

import pytest

from debilgi.language import yes_or_no

LINES = (
    "Кожа ящериц сухая и покрыта чешуёй.",
    "Ящерицы не меняют цвет от холода, но от страха бледнеют.",
    "Вклады соседей в общий забор неодинаковы.",
    "Мост не всегда разводят зимой.",
    "Ночных поездов в посёлке нет.",
)


@pytest.mark.parametrize("question, answer", [
    ("Покрыта ли чешуёй кожа ящериц?", "да"),
    ("Меняют ли ящерицы цвет от холода?", "нет"),
    ("Одинаковы ли вклады соседей в забор?", "нет"),
    ("Есть ли в посёлке ночные поезда?", "нет"),
    ("Разводят ли мост зимой?", None),
    ("Растут ли в саду груши?", None),
    ("Покрыта кожа чешуёй?", None),
])
def test_answered(question, answer):
    said = yes_or_no.answered(question, LINES)
    assert (said and said.text) == answer
