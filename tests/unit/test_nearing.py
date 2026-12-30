"""What a formula comes ever nearer to, how fast it grows, and what had grown so."""

import re
from fractions import Fraction

import pytest

from debilgi.language.generative_planner import _in_signs
from debilgi.reckoning import nearing, shares


@pytest.mark.parametrize(("asked", "said"), [
    ("Чему равен lim(x→2) (x^2 - 4)/(x - 2)?", "4"),  # (there is nothing at 2 itself)
    ("Найди lim(x→∞) (3x^2 + x)/(x^2 - 5)?", "3"),
    ("Чему равен предел (x^3 - 8)/(x - 2) при x → 2?", "12"),
    ("lim(яблоко→2) (яблоко + 1) = ?", "3"),
    ("Найдите производную x^4 - 3x + 2", "4x^3 - 3"),
    ("Найди производную функции y = (x + 1)/(x - 1)", "-2/(x^2 - 2x + 1)"),
    ("f(x) = x^3 - 2x. Чему равно f'(2)?", "10"),
    ("d/dt (t^3) = ?", "3t^2"),
    ("Чему равен ∫ (6x^2 - 4x) dx?", "2x^3 - 2x^2 + C"),
    ("Найдите первообразную x^3", "x^4/4 + C"),
])
def test_what_is_asked_by_a_name_that_was_learnt(asked, said):
    assert _in_signs(asked, []) == said


@pytest.mark.parametrize("asked", [
    "Чему равен lim(x→0) 1/x?",  # up from one side, down from the other
    "Найди производную sh x",  # nothing was told of it
    "Производная маршрута x = 2?",
    "Какая производная у этой штуки?",
    "Привет, как дела?",
])
def test_what_can_not_be_told_is_not(asked):
    assert nearing.answered(asked) is None


def test_how_fast_is_reckoned_by_coming_nearer_and_not_by_a_rule():
    square = nearing.Formula(nearing._row([0, 0, 1]))
    assert nearing.grows_at(square, Fraction(3)) == 6
    assert nearing.grows(square) == nearing.Formula(nearing._row([0, 2]))
    assert nearing.grows(nearing.had_grown(square)) == square


@pytest.mark.parametrize("names", [
    {"lim": "☂", "→": "♠", "'": "★", "∫": "♣"},
    {"lim": " яблоко ", "→": " груша ", "'": " слива ", "∫": " вишня "},
    {"lim": "∫", "∫": "lim", "'": "→", "→": "'"},
])
def test_a_name_is_what_it_asks_for_and_not_how_it_looks(names):
    def called(line):
        return re.sub("|".join(map(re.escape, names)), lambda m: names[m[0]], line)

    lines = [called(line) for line in (shares._LESSONS / "nearing.txt").read_text(
        encoding="utf-8").splitlines() if line[:1] != "#" and not re.search("[а-я]", line)]
    known = shares.lesson().signs
    frames = nearing.learn(lines, known).frames

    def worth(line):
        return {nearing.DEEDS[deed](cut.formula, cut.place) for frame, deed in frames.items()
                for cut in nearing._cut_by(frame, nearing._line(called(line)), known)}

    assert worth("lim(x→4) (x^2 - 16)/(x - 4)") == {8}
    assert worth("(x^4 + x)'(2)") == {33}


@pytest.mark.parametrize(("asked", "said"), [
    ("∫ 5dx/(3 + 2x^2)", "5√6arctg(√6x/3)/6 + C"),
    ("∫ ((5dx)/(3 + 2x^2))", "5√6arctg(√6x/3)/6 + C"),
    ("∫ dx/x", "ln|x| + C"), ("∫_0^1 dx/(1 + x^2)", "π/4")])
def test_the_letter_may_stand_in_what_is_divided(asked, said):
    assert nearing.answered(asked) == said
