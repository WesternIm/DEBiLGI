"""The same formula said shorter, or as a product: checked at numbers, not by rules."""

import random
from fractions import Fraction

import pytest

from debilgi.reckoning import shorter


@pytest.mark.parametrize(("asked", "said"), [
    ("Сократите дробь. (a^2 - 4)/(6a - 3a^2)", "-(a + 2)/(3a)"),
    ("Упростите выражение. (m + 6)^2 - 4(m + 1)^2", "4m - 3m^2 + 32"),
    ("Упростите. (a^2 + b^2 - 4 + 2ab)/(a^2 - b^2 + 4 + 4a)", "(a + b - 2)/(a - b + 2)"),
    ("Упростите выражение. (a^(-1) + b^(-1))(b^(-2) - a^(-2))^(-1)", "ab/(a - b)"),
    ("Упростите выражение. 2√98 - 3√32 + 5√18", "17√2"),
    ("Вычислите. √(19 - 8√3) + √3", "4"),
    ("Разложите на множители. x^4 - 1", "(x^2 + 1)(x + 1)(x - 1)"),
    ("Разложите на множители. 2ab + 4b", "2b(a + 2)"),
    ("Разложите квадратный трехчлен на множители. x^2 - 6x + 2",
     "(x - √7 - 3)(x + √7 - 3)"),
    ("Упростите. (sin(α+β) - 2cosα * sinβ)/(cos(α+β) + 2sinα * sinβ)", "tg(α - β)"),
    ("Упростите выражение. ctgx - tgx", "2 * ctg 2x"),
    ("Упростите выражение. (sinx + cosx)^2 - sin2x", "1"),
])
def test_it_is_said_shorter(asked, said):
    assert shorter.answered(asked) == said


@pytest.mark.parametrize("line", [
    "Упростите выражение. √(a^2)",  # (it is |a|, not a)
    "Вася купил 3 - 4 яблока", "Привет!", "Упростите. a", "Нарисуй график. x^2 - 4",
    "Разложите на множители. x^2 + x + 1", "Упростите. x/0 + x",
])
def test_nothing_is_said_where_it_is_not_sure(line):
    assert shorter.answered(line) is None


def test_whatever_is_said_is_as_much_as_was_told():
    any_of = random.Random(3)
    said = 0
    for _ in range(40):
        a, b, c, d = (any_of.randint(1, 6) for _ in range(4))
        told = any_of.choice((
            f"({a}x + {b})^2 - {c}x", f"({a}x^2 - {a * b * b}y^2)/(x + {b}y)",
            f"{a}/(x + {b}) + {c}/(x - {d})", f"({a}x + {b})({c}x - {d}) - {a * c}x^2"))
        made = shorter.answered(f"Упростите выражение. {told}")
        if made is None:
            continue
        said += 1
        one, two = (shorter._heard(t)[1] if any(z in t for z in "+-*/^(") else None
                    for t in (told, made))
        at = {"x": 17 / 7, "y": 5 / 3}
        much = shorter._worth(one.node, one.deeds, at)
        again = float(Fraction(made.replace(",", "."))) if two is None and made.isdigit() else (
            None if two is None else shorter._worth(two.node, two.deeds, at))
        assert again is None or abs(much - again) < 1e-7 * max(1, abs(much)), (told, made)
    assert said > 30
