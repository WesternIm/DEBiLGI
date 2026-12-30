"""A formula as it is printed is read as the same formula in signs (tasks of an open exam)."""

import pytest

from debilgi.language.entities import render_message_content
from debilgi.reckoning.marked import in_signs


@pytest.mark.parametrize(("written", "said"), [
    (r"Вычислите. \((31-7\frac38)-(5-\frac27)\)", "Вычислите. (31-7 3/8)-(5-(2/7))"),
    (r"\(sin\frac{x}5\ge\frac13\)", "sin(x/5)≥(1/3)"),
    (r"\(y = \sqrt[3]{x} + 5x\)", "y = (x)^(1/3) + 5x"),
    (r"\(\int\limits_2^5\frac{3}{x}dx\)", "∫ от 2 до 5 (3/x)dx"),
    (r"углов равен 65\(^\circ\).", "углов равен 65°."),
    (r"\(\begin{cases} sinx<0,4 \\ cosx\ge0,3 \\ \end{cases}\)", "sinx<0,4; cosx≥0,3"),
    (r"\(y = x^53^x\)", "y = x^5*3^x"),
    (r"\(y = {x^5}{3^x}\)", "y = x^5*3^x"),
    (r"в 9,0 · 10\(^{24}\) атомов и 10^24 штук", "в 9,0 * 10^24 атомов и 10^24 штук"),
])
def test_marks_are_put_in_signs(written, said):
    assert in_signs(written) == said


@pytest.mark.parametrize("line", [
    r"Лежит в C:\new\table.txt", r"\(\nosuchmark{x}\)", "Кот спит.", r"```\frac{1}{2}```"])
def test_what_no_line_tells_of_stays(line):
    assert in_signs(line) == line


@pytest.mark.parametrize(("written", "said"), [
    ("Выполните действия. 36 · (98 – 47) : 17 =", "Выполните действия. 36 * (98 - 47) : 17 = ?"),
    ("Встреча 10:30 – 11:45", "Встреча 10:30 – 11:45"),
    ("Война 1941 – 1945 годов", "Война 1941 – 1945 годов")])
def test_signs_of_a_book(written, said):
    assert in_signs(written) == said


def test_the_message_is_read_so():
    assert render_message_content(r"Решите уравнение. \(y^2 - 8y + 15 = 0\)", {}) == (
        "Решите уравнение. y^2 - 8y + 15 = 0")
