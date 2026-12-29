"""sin, ln, e^x: how fast they grow is found by coming nearer, not written down."""

import math

import pytest

from debilgi.reckoning import nearing, smooth


@pytest.mark.parametrize(("asked", "said"), [
    ("Найдите производную sin x", "cos(x)"),
    ("Чему равна f'(2), если f(x) = 3 + 4x - 6lnx?", "1"),
    ("Найдите значение производной функции y = cos x при x = π/2", "-1"),
    ("Найдите производную y = cos 3x + 5sin x", "5cos(x) - 3sin(3x)"),
    ("Найдите первообразную 6x^5 + 3cos(2x+7)", "x^6 + 3sin(2x + 7)/2 + C"),
    ("d/dt (e^(3t)) = ?", "3e^(3t)"),
    ("Чему равен lim(x→0) sin(x)/x?", "1"),
    ("lim(x→∞) (1 + 1/x)^x = ?", "e"),
    ("∫ 1/x dx = ?", "ln|x| + C"),
    ("∫ x*sin(x) dx = ?", "-x*cos(x) + sin(x) + C"),
    ("Чему равен sin 30°?", "1/2"),
    ("Чему равен ln(e^2)?", "2"),
    ("∫_1^e(5)/(x)dx = ?", "5"),
    ("Чему равен ∫_0^π sin x dx?", "2"),
    ("∫_1^2 1/x dx = ?", "ln(2)"),
    ("∫ от 0 до 1 e^(x^2) dx = ?", "примерно 1,4627"),
    ("∫_0^∞ e^(-x) dx = ?", "1"),
    ("f(x) = x^2. Чему равен ∫_0^3 f(x) dx?", "9"),
    ("Найдите производную arctg x", "1/(x^2 + 1)"),
    ("Вычислите: sin(arctg(3/4))", "3/5"),
    ("∫ x*e^(x^2) dx = ?", "e^(x^2)/2 + C"),
    ("∫ (7dx)/(3 + 5x^2) = ?", "7√15arctg(√15x/3)/15 + C"),
    ("lim(x→∞) arctg x = ?", "π/2"),
    ("Чему равно sin(π/4)?", "√2/2"),
    ("Чему равно sin10°*sin50°*sin70°?", "1/8"),
    ("∫ ctg^2 x dx = ?", "-x - ctg(x) + C"),
    ("Чему равно число π?", "примерно 3,1416"),
    ("Чему равен sin(1)?", "примерно 0,84147"),
])
def test_asked(asked, said):
    assert nearing.answered(asked) == said


@pytest.mark.parametrize("line", [
    "Там было пи человек", "Я люблю tg группу",
    "Чему равен lim(x→0) sin(1/x)?", "Чему равен ln(0)?",
    "∫_(-1)^1 1/x dx = ?", "Чему равен arcsin 2?", "Он ехал от 0 до 3 часов",
    "∫ e^(x^2) dx = ?"])
def test_nothing_is_made_up(line):
    assert nearing.answered(line) is None


def test_area_is_found_to_be_the_last_less_the_first():
    law = smooth.laws()["gathered"]
    assert (law.left.name, law.right.name) == ("at the last", "at the first")
    assert smooth._put(law, {"at the last": smooth.number(9), "at the first": smooth.number(
        2)}) == smooth.number(7)


def test_a_name_is_only_what_the_lines_show():
    lines = {"гоп": [("0", "0"), ("π/2", "1")], "хлоп": [("0", "1"), ("π", "-1")],
             "мимо": [("0", "5"), ("1", "7")]}
    assert smooth.named_by(lines) == {"гоп": "sine", "хлоп": "cosine"}


@pytest.mark.parametrize("formula", [
    "x^3*2^x", "ln(tg x)", "√(x+1)*sin x", "e^(-x)/x", "ln(√(x+1)-√x)", "sin^2 x", "x^x"])
def test_growth_is_as_by_coming_nearer(formula):
    made = smooth.read(formula, smooth.names())
    quick, step = smooth.grows(made), 1e-5
    for x in (0.4, 0.9, 1.3):
        near = (smooth.worth(made, x + step) - smooth.worth(made, x - step)) / (2 * step)
        assert math.isclose(smooth.worth(quick, x), near, rel_tol=1e-4, abs_tol=1e-6)
