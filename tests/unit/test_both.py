"""Several letters at once. (Written for the test; the open exam questions are measured apart.)"""

import pytest

from debilgi.reckoning import holds


@pytest.mark.parametrize(("asked", "said"), [
    ("Решите систему уравнений: 4x + 3y = 10; x - 2y = -3", "x = 1, y = 2"),
    ("Решите систему уравнений: H*r = 8000,5; H - 60,2 = 7,3", "H = 67,5, r = 16001/135"),
    ("Решите систему уравнений: x^2 + y^2 = 4000000; y = 3x", "x примерно -632,46, y примерно "
     "-1897,4 или x примерно 632,46, y примерно 1897,4"),
    ("Решите систему уравнений. x(y - 1) = 12; x/(y - 1) = 3", "x = -6, y = -1 или x = 6, y = 3"),
    ("Найдите точку пересечения графиков функций y = 4x - 7 и y = x + 2.", "x = 3, y = 5"),
    ("Найдите значение y. 5x - 2y = 11; x + y = 5", "y = 2"),
    ("Решите систему уравнений: a + b + c = 6; a - b = 1; b + 2c = 4", "a = 3, b = 2, c = 1"),
    # there is no end of such places, and it does not name one of them as the answer
    ("Решите систему уравнений: x + y = 2; 2x + 2y = 4", None),
    ("Решите систему уравнений: x + y = 2; x + y = 3", None),
])
def test_all_lines_at_once(asked, said):
    assert holds.answered(asked) == said
