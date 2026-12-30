"""What a formula is like. (Written for the test; the open exam questions are measured apart.)"""

import pytest

from debilgi.reckoning import like


@pytest.mark.parametrize(("asked", "said"), [
    ("Найдите область определения функции y = 1/√(9 - x^2)", "(-3; 3)"),
    ("Найдите область определения функции: f(x) = (x + 1)/(x^2 - 9)", "(-∞; -3) ∪ (-3; 3) ∪ (3; ∞)"),
    ("Найдите область значений функции y = 4 - 3sin x", "[1; 7]"),
    ("Найдите область значений функции y = 3^x - 2", "(-2; ∞)"),
    ("Найдите множество значений функции y = 5 + 4x - x^2", "(-∞; 9]"),
    ("Найдите наибольшее значение функции y = x^3 - 12x на отрезке [-3; 3]", "16"),
    ("Найдите наименьшее значение функции y = x + 25/x на отрезке [1; 10]", "10"),
    ("Найдите промежутки убывания функции y = x^3 - 12x", "[-2; 2]"),
    ("Найдите период функции y = cos(3x + 1)", "2π/3"),
    ("Найдите нули функции y = x^2 - 9", "x = -3 или x = 3"),
    # it comes near to 1 and is never it
    ("Найдите наибольшее значение функции y = x^2/(x^2 + 1)", None),
    # what is asked was never met in a lesson
    ("Найдите обратную функцию для функции y = 2x + 1", None),
    ("Вася пишет функции y = 2x + 1", None),
])
def test_what_it_is_like(asked, said):
    assert like.answered(asked) == said
