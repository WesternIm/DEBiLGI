"""Formulas told with names longer than a letter, in any script's marks, and one after another."""

from __future__ import annotations

import pytest

from debilgi.language.marks import words
from debilgi.language.same_marks import same_marks
from debilgi.reckoning.written import answered


def test_the_marks_of_any_script_are_the_same_marks() -> None:
    assert same_marks("什么？a，b。（1＋2）＝3；؟ ،") == "什么?a,b.(1+2)=3;? ,"
    assert same_marks("x² «да» — … ¿ × 😀") == "x² «да» — … ¿ × 😀"
    assert words("谁 发现 了 感应 ？")[-1] == "?"


@pytest.mark.parametrize("asked, said", [
    ("price = 100. count = 3. total = price * count. Чему равно total?", "total = 300"),
    ("user_count = 7. limit = user_count * 2. Чему равно limit?", "limit = 14"),
    ("x1 = 5. x2 = x1 + 2. Чему равно x2?", "x2 = 7"),
    ("a = 4. b = a * 3. c = b + 2. Чему равно c?", "c = 14"),
    ("c = b + 2. b = a * 3. a = 4. Чему равно c?", "c = 14"),
    ("скорость = путь / время. путь = 100, время = 5. Чему равна скорость?", "скорость = 20"),
    ("скорость = путь / время. Как найти время?", "время = путь / скорость"),
    ("已知 S = v * t，求 t？", "t = S / v"),
    ("已知F＝m*a。m＝5，a＝10。求F？", "F = 50"),
    ("计算（12＋8）*5？", "(12 + 8) * 5 = 100"),
])
def test_a_formula_is_read_by_its_own_names(asked, said) -> None:
    assert answered(asked) == said


@pytest.mark.parametrize("asked", [
    # here «=» would be a step and not a sameness, and that is not learnt yet
    "x = 5. x = x + 1. Чему равно x?", "x = 5. x = 6. Чему равно x?",
    "x = 5. x += 3. Чему равно x?",
    # a sign that was not taught, a name nothing was told of, words that are no names
    "2 ** 3 = ?", "Сколько будет 10 // 3?", "a > 5. a = 3. Чему равно a?",
    "a = 2. b = a + 1. c = 7. Чему равно d?", "a = 2. b = a + 1. Чему равно a?",
    "x² + 1 = 5, чему равен x?", "Петя = дурак?", "кто-то = дурак?", "2 яблока + 3 яблока = ?",
    "Цена = 5 рублей. Сумма = цена * 3. Чему равна сумма?",
])
def test_what_is_not_all_understood_is_left(asked) -> None:
    assert answered(asked) is None


@pytest.mark.parametrize("asked, said", [
    # the formula alone does not say how many: what it would have to be told
    ("z = a + b. Чему равно z?", "a = ?, b = ?"),
    ("已知复数 z = (1 + i) * (2 - i)，求 z?", "i = ?"),
    ("F = m * a. m = 5. Чему равно F?", "a = ?"),
    ("a = b + 2. c = a * 3. Чему равно c?", "b = ?"),
    ("total = price * count. price = 50. Чему равно total?", "count = ?"),
    # asked how to find it, the formula is the answer
    ("S = v * t. Как найти S?", "S = v * t"),
    ("S = v * t. Чему равно v?", "v = S / t"),
    ("m = 5. Чему равно F?", None),
])
def test_what_is_missing_is_told_and_nothing_is_echoed(asked, said) -> None:
    assert answered(asked) == said


@pytest.mark.parametrize("before, asked, said", [
    (["a = 5", "a = a + 3"], "Чему равно a?", "a = 8"),
    ([], "x = 7; x = x * 2; Чему равен x?", "x = 14"),
    (["a = 5", "y = a * 2", "a = a + 3"], "Чему равен y?", "y = 10"),  # (said of what it was)
    (["a = 5", "a = a + 3", "y = a * 2"], "Чему равен y?", "y = 16"),
    (["шмяк = 4", "шмяк = шмяк * шмяк"], "Чему равен шмяк?", "шмяк = 16"),
    (["x = 2 * x - 4"], "Чему равен x?", "x = 4"),  # (told of nowhere before: it is found)
    (["b = b + 1"], "Чему равно b?", None),
    (["a = 2", "a = a - 9", "a = a * 3"], "Чему равно a?", "a = ?"),  # (below nought: not learnt)
])
def test_a_name_said_by_itself_is_a_step(before, asked, said):
    from debilgi.reckoning import written

    assert written.recalled(asked, before) == said
