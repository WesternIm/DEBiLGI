"""A formula written long ago is used when a task needs it."""

import pytest

from debilgi.reckoning.written import recalled

BEFORE = ["привет", "Скорость = путь / время.", "как дела?", "v = 2", "S = v * t, это формула",
          "v = 5"]


@pytest.mark.parametrize(("line", "said"), [
    ("путь = 100. время = 4. Чему равна скорость?", "Скорость = 25"),
    ("Какая скорость, если путь = 60, время = 2?", "Скорость = 30"),
    ("время = 5. Скорость = 8. Какой путь?", "путь = 40"),  # turned round
    ("t = 3. Чему равно S?", "S = 15"),  # v was told twice, the later one counts
    ("Чему равно S?", "t = ?"),  # what is still to be told
    ("Чему равно v?", "v = 5"),
])
def test_what_was_written_before_is_used(line, said):
    assert recalled(line, BEFORE) == said


@pytest.mark.parametrize("line", [
    "Где скорость?", "Ты видел скорость?", "Чему равна масса?", "Какая у тебя скорость?",
    "Сколько тебе лет?", "скорость большая", "2 + 3 = ?",
])
def test_where_no_such_amount_is_asked_nothing_is_recalled(line):
    assert recalled(line, BEFORE) is None


def test_with_nothing_written_before_nothing_is_recalled():
    assert recalled("Чему равна скорость?", []) is None
