"""Names with brackets after them: what the brackets do is learnt, and a call is worked out."""

import pytest

from debilgi.language.generative_planner import _in_signs
from debilgi.reckoning import calls


@pytest.mark.parametrize(("line", "said"), [
    ("f(x) = 2 * x + 1. Чему равно f(3)?", "f(3) = 7"),
    ("f(a, b) = a - b. Сколько будет f(7, 2)?", "f(7, 2) = 5"),
    ("f(x) = x + 1, g(x) = 2 * x. Чему равно f(g(4))?", "f(g(4)) = 9"),
    ("Чему равно f(3), если f(x) = x + 4?", "f(3) = 7"),
    ("двойное(х) = 2 * х. Сколько будет двойное(21)?", "двойное(21) = 42"),
    ("f(x) = 2 * x + 1. f(x) = 7. Чему равен x?", "x = 3"),
    ("компот(яблоко) = 2 * яблоко + 1. Чему равно компот(3)?", "компот(3) = 7"),
])
def test_a_call_is_worked_out(line, said):
    assert _in_signs(line, []) == said


def test_a_comma_may_be_in_a_number():
    told, _ = calls.told_in("f(x) = 2 * x. g(a, b) = a - b")
    assert calls.in_full("f(1,5)", told, calls._in_order) == "(2 * (1,5))"
    assert calls.in_full("g(7,5)", told, calls._in_order) == "((7) - (5))"


def test_what_a_name_is_may_be_told_before():
    receipt = {"attempts": []}
    assert _in_signs("Чему равно f(10)?", ["f(x) = 3 * x + 2"], receipt=receipt) == "f(10) = 32"
    assert receipt["source_only"] is False


@pytest.mark.parametrize("line", [
    "Чему равно f(3)?",  # nothing was told of it
    "f(x) = f(x) + 1. Чему равно f(2)?",  # no end
    "f(x) = x + 1. Чему равно f(2, 3)?",  # one too many
    "Сидим в баре (старом). Чему равно f(3)?",
])
def test_what_was_not_told_is_not_known(line):
    assert _in_signs(line, []) is None


def test_what_brackets_do_is_settled_by_the_lines():
    def worth(line):
        return calls._worth(line)

    one = ["f(x) = x; f(3) = 3"]  # so it is with any of the readings of one place
    assert calls.learnt_from(one, worth) is None
    assert calls.learnt_from(["f(a, b) = a - b; f(7, 2) = 5"], worth) is calls._in_order
    turned = ["f(a, b) = a - b; f(2, 7) = 5"]  # where people write it the other way
    assert calls.learnt_from(turned, worth) is calls._from_the_end
