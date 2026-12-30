"""What a function gives is reckoned from the way it is written (functions of open repositories)."""

from fractions import Fraction

import pytest

from debilgi.reckoning import coded

BOUNDS = '''def _is_valid_boundary(rows, columns, row, column):
    """Truncate random sample"""
    if row < rows and row >= 0 and column < columns and column >= 0:
        return True
    return False'''
SIGN = '''def default_cmp(x, y):
    """ Default comparison function """
    if x < y:
        return -1
    elif x > y:
        return +1
    else:
        return 0'''
DIGITS = """static unsigned digits(unsigned x) {
        int d = 1;
        while (x > 9) {
            x /= 10;
            ++d;
        }
        return d;
    }"""
FACTORIAL = """double factorial(double k)
{
    return (k <= 1) ? 1 : k * factorial (k - 1);
}"""
LEAST = """func minInt(a, b int) int {
	if a <= b {
		return a
	}
	return b
}"""
MEAN = """function average(x,y) {
    return (x + y) / 2;
}"""


@pytest.mark.parametrize(("language", "source", "asked", "gives"), [
    ("python", BOUNDS, "_is_valid_boundary(5, 5, 4, 8)", "0"),
    ("python", BOUNDS, "_is_valid_boundary(5, 9, 4, 8)", "1"),
    ("python", SIGN, "default_cmp(3, 6)", "-1"), ("python", SIGN, "default_cmp(6, 3)", "1"),
    ("c", DIGITS, "digits(1234)", "4"), ("c", FACTORIAL, "factorial(5)", "120"),
    ("go", LEAST, "minInt(8, 5)", "5"), ("javascript", MEAN, "average(9, 8)", "8,5")])
def test_a_function_is_reckoned_as_it_runs(language, source, asked, gives):
    said = coded.answered(f"Вот код на {language}:\n{source}\nЧто вернёт {asked}?")
    assert said == f"{asked} = {gives}"


def test_one_writing_gives_what_its_language_has_it_give():
    """«7 / 2» of whole numbers is cut in C and is not in JavaScript."""
    languages, deeds = coded.book()
    mean = coded.functions(MEAN)[0]
    given = [Fraction(9), Fraction(8)]
    assert coded.result(mean, given, languages["c"], deeds) == 8
    assert coded.result(mean, given, languages["javascript"], deeds) == Fraction(17, 2)


@pytest.mark.parametrize("text", [
    "def getMax(a, b)\n  return (a <=> b) == -1 ? b : a\nend\nЧто вернёт getMax(4, 2)?",
    "Вася (мой брат) купил 3 яблока.", "f(x) = 2 * x + 1. Чему равно f(3)?"])
def test_what_is_not_known_is_not_told(text):
    assert coded.answered(text) is None


@pytest.mark.parametrize(("asked", "said"), [
    ("def mid(a, b): return (a + b) / 2. Что вернёт mid(70, 76)?", "mid(70, 76) = 73"),
    ("def f(x): y = x * 2; return y + 1. Что вернёт f(7)?", "f(7) = 15"),
    ("Что вернёт f(3), если def f(x): return x ** 2", "f(3) = 9"),
    ("def f(x):\n    if x > 5: return 1\n    return 0.5\nЧто вернёт f(7)?", "f(7) = 1"),
])
def test_code_written_on_one_line(asked, said):
    assert coded.answered(asked) == said
