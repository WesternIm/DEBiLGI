"""For which numbers a line of signs is true (lines of open exam tasks, their own answers)."""

import math

import pytest

from debilgi.reckoning import grid, holds, shares


@pytest.mark.parametrize(("line", "true"), [
    ("x^2+2x-8>0", "(-∞; -4) ∪ (2; ∞)"), ("2x^2+7x-15<0", "(-5; 1,5)"),
    ("|x+2|>3", "(-∞; -5) ∪ (1; ∞)"), ("(x^2+x-6)/(x-4)≤0", "(-∞; -3] ∪ [2; 4)"),
    ("5≤ 3x + 2 ≤ 14", "[1; 4]"), ("log_2(x-4)+log_2(x-3)≤1", "(4; 5]"),
    ("√(x^2-4x)<6+x", "(-2,25; 0] ∪ [4; ∞)"), ("2*4^x-5*6^x+3*9^x>0", "(-∞; -1) ∪ (0; ∞)"),
    ("sinx+cosx≥0", "[-π/4 + 2πk; 3π/4 + 2πk]"), ("4sin^2x≤1", "[-π/6 + πk; π/6 + πk]")])
def test_where_one_is_more(line, true):
    assert holds.answered(f"Решите неравенство. {line}") == true


@pytest.mark.parametrize(("line", "true"), [
    ("√(7 - x) = 7 - x", "x = 6 или x = 7"),
    ("x^4-5x^2+6=0", "x = -√3 или x = -√2 или x = √2 или x = √3"),
    ("5^(x^2-4x+2)=1/25", "x = 2"), ("3*4^x+6^x-2*9^x=0", "x = 1"),
    ("log_2^2(x)-6log_2(x)+9=0", "x = 8"), ("x^(log_2(x)-3)=1/4", "x = 2 или x = 4"),
    ("√3sinx+cosx=1", "x = 0 + 2πk или x = 2π/3 + 2πk")])
def test_where_both_are_the_same(line, true):
    assert holds.answered(f"Решите уравнение. {line}") == true


@pytest.mark.parametrize(("asked", "said"), [
    ("Найдите сумму корней уравнения. 3x^2 - 7x + 2 = 0", "7/3"),
    ("Найдите сумму кубов корней уравнения. x^2 + 2x - 4 = 0", "-32"),
    ("Найдите количество целых решений системы неравенств. 3(x+1)<2x+3; 3(x+4)>0", "3"),
    ("Найдите количество целых решений системы неравенств. x^2<10; x>0", "3")])
def test_what_is_asked_of_them_is_learnt(asked, said):
    assert holds.answered(asked) == said


@pytest.mark.parametrize("text", [
    "Если 0 < a < b, то что из этого верно:", "Вася > Петя", "x < y",
    "Составьте уравнение прямой 2x + 1 = 0"])
def test_what_asks_for_something_else_is_let_be(text):
    assert holds.answered(text) is None


def test_what_was_found_is_so_for_any_number_tried():
    all_of, _ = holds._relations(["(5x+2)/(x-3) ≤ |x-2|-4"])
    found = holds.found(all_of)
    for n in range(-3000, 3000):
        x = n / 97 + 0.00123
        assert all_of[0].true(x) == any(p.low < x < p.high for p in found.pieces)
    assert math.inf in {p.high for p in found.pieces}


def test_a_number_by_the_very_word_asked_for_is_of_something_else():
    assert grid.answered("Найдите радиус окружности, вписанной в правильный шестиугольник "
                         "со стороной 3.") is None
    assert grid.answered("Определите периметр треугольника, если ребро куба равно 8 см.") is None


def test_what_goes_on_for_ever_stands_in_brackets():
    assert shares.answered("Сколько будет 0,2(3) + 0,(6)?").endswith("= 9/10")


@pytest.mark.parametrize(("asked", "said"), [
    ("Найдите значение выражения 4(х + 3) + 5х, при х = 2.", "30"),
    ("Вычислите значение выражения ((a-b)^2-c^2)/(a-b+c), при a=7, b=-2, c=-3.", "12"),
    ("Найдите значение выражения 3a^2 - 3ax - 5a + 5x, при a = 2, x= -1.", "3")])
def test_letters_that_are_told_are_put_in(asked, said):
    assert holds.answered(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("Решите неравенство 0,5*(1+z)^3 < 1,7", "(-∞; примерно 0,50369)"),
    ("При каких x верно x^2 - 7 < 0?", "(-√7; √7)"),
    ("При каких x x^2 - 7 < 0?", "(-√7; √7)"), ("При каких x 3x < 7?", "(-∞; 7/3)")])
def test_an_end_with_no_plain_number_is_told_as_near(asked, said):
    assert holds.answered(asked) == said
