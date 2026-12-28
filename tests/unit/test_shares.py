"""Parts, equations and what is asked of numbers, learnt from true lines and shown requests."""

from __future__ import annotations

from fractions import Fraction

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.reckoning import shares


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("asked, said", [
    ("Сколько будет 15% от 40?", "15% от 40 = 6"),
    ("Вычислите 1,5 + 2,25", "1,5 + 2,25 = 3,75"),
    ("Сколько будет 2/3 + 1/4?", "2/3 + 1/4 = 11/12"),
    ("Найдите четверть от 36", "четверть от 36 = 9"),
    ("Чему равен √64 - 3?", "√64 - 3 = 5"),
    ("Вычислите 4 - 9", "4 - 9 = -5"),
    ("Решите уравнение 7x - 4 = 3x + 12", "x = 4"),
    ("Решите уравнение 5x = 8", "x = 1,6"),
    ("Решите уравнение 3x = 8", "x = 8/3"),
    ("Решите уравнение 6 - x = 9", "x = -3"),
    ("Решите уравнение x² = 36", "x = -6 или x = 6"),
    ("Решите уравнение x² - 9x + 20 = 0", "x = 4 или x = 5"),
    ("5(x - 1) = 20", "x = 5"),
    ("Сколько процентов составляет 9 от 36?", "9 / 36 = 25%"),
    ("Найдите число, если 15% от него равны 6", "6 / 15% = 40"),
    ("Число 70 увеличили на 30%. Сколько получилось?", "70 * (1 + 30%) = 91"),
    ("Диван стоил 20000 рублей. Цена снизилась на 5%. Сколько стоит диван?",
     "20000 * (1 - 5%) = 19000"),
    ("У Ани были яблоки. Половина яблок — это 7. Сколько яблок было у Ани?", "7 / 0,5 = 14"),
    ("Число 27 составляет 90% от другого числа. Найдите другое число.", "27 / 90% = 30"),
    ("На ёлке висело 60 игрушек. Упало 15%. Сколько игрушек не упало?", "60 * (1 - 15%) = 51"),
    ("На ёлке висело 60 игрушек. Упало 15%. Сколько игрушек упало?", "15% * 60 = 9"),
    ("В классе 25 учеников. 40% учеников девочки. Сколько в классе девочек?", "40% * 25 = 10"),
    ("В саду 60 деревьев. 15% деревьев груши. Сколько в саду груш?", "15% * 60 = 9"),
    ("Найдите среднее арифметическое чисел 3, 7 и 11", "(3 + 7 + 11) / 3 = 7"),
])
def test_it_is_worked_out(asked, said) -> None:
    assert shares.answered(asked) == said


@pytest.mark.parametrize("asked", [
    "Я на 80% уверен",
    "Приду в 5-6 вечера",
    "Ты съел 3/4 пирога?",
    "У меня 20% зарядки, что делать?",
    "Диван стоил 20000 рублей. Цена снизилась на 5%. Сколько стоит кресло?",  # told of another
    "В саду 60 деревьев. 15% деревьев груши. Сколько в саду деревьев?",  # it is told
    "Скидка 10%. Сколько стоит диван?",
    "Диван стоил 9000 рублей. Скидка 10%. Доставка 500 рублей. Сколько всего платить?",
    "Решите уравнение x² = -4",
    "Решите уравнение x = x + 1",
    "Решите уравнение x² = 2",  # there is one, and it cannot be written down
    "Найдите x",
])
def test_what_is_not_asked_or_cannot_be_told_is_left(asked) -> None:
    assert shares.answered(asked) is None


def test_what_was_told_before_is_used() -> None:
    before = ["Привет", "Диван стоил 8000 рублей.", "Цена выросла на 10%."]
    assert shares.answered("Сколько стоит диван?", before) == "8000 * (1 + 10%) = 8800"
    assert shares.answered("Диван красивый?", before) is None


def test_a_sign_means_what_its_lines_say() -> None:
    # the same marks with other meanings: nothing about them is known beforehand
    signs = shares.Signs.learn(["2 + 3 = 5", "7 - 2 = 5", "4 - 1 = 3", "3 ~ 2 = 6", "4 ~ 2 = 8",
                                "5 ¤ = 25", "3 ¤ = 9", "80 § = 8", "50 § = 5"])
    assert signs.worth(signs.tree(shares.tokens("5 ~ 3"))) == 15
    assert signs.worth(signs.tree(shares.tokens("7 ¤"))) == 49
    assert signs.worth(signs.tree(shares.tokens("5 §"))) == Fraction(1, 2)


def test_an_order_no_line_settled_is_not_reckoned() -> None:
    signs = shares.Signs.learn(["2 + 3 = 5", "4 + 1 = 5", "3 * 2 = 6", "2 * 4 = 8"])
    with pytest.raises(shares.NotKnown):
        signs.tree(shares.tokens("1 + 2 * 3"))
    assert signs.worth(signs.tree(shares.tokens("1 + (2 * 3)"))) == 7


def test_a_way_is_found_from_requests_with_answers() -> None:
    signs = shares.lesson().signs
    known = shares.learn(signs, [
        ("Сколько ног у 4 птиц по 2?", "8"), ("Сколько ног у 3 птиц по 6?", "18"),
        ("Сколько лап у 5 птиц по 3?", "15")])
    request = shares.heard("Сколько лап у 7 птиц по 4?", signs)
    way = known.way_of(request)
    assert way is not None and shares._gives(way.tree, request, signs) == 28


def test_off_only_whole_numbers(monkeypatch) -> None:
    from debilgi.language import asking

    assert asking._in_numbers("Решите уравнение 3x = 12", ())
    monkeypatch.setenv("DEBILGI_THOUGHT_SHARES", "0")
    assert not asking._in_numbers("Решите уравнение 3x = 12", ())


def test_a_percent_is_told_only_where_one_is_asked_for() -> None:
    told = ["В минуте 60 секунд.", "В часе 60 минут."]
    assert shares.answered("Сколько секунд в минуте?", told) is None
    assert "%" in shares.answered("Сколько процентов составляет 12 от 48?")


@pytest.mark.parametrize("asked, comes_to", [
    ("В цистерне 300 литров. Вылили 15%. Сколько литров вылили?", "45"),
    ("В цистерне 300 литров. Вылили 15%. Сколько литров осталось?", "255"),
    ("У Маши было 50 тенге. Маша отдала 20%. Сколько тенге отдала Маша?", "10"),
    ("У Маши было 50 тенге. Маша отдала 20%. Сколько тенге осталось у Маши?", "40"),
    ("Петя раздал 12 конфет поровну трём друзьям. Сколько конфет получил каждый друг?", "4"),
    ("Бабушка испекла 24 пирожка. Она разделила их поровну между 8 внуками. "
     "Сколько пирожков получил каждый внук?", "3"),
    ("Сапожник сшил 45 пар. Их разложили поровну в 9 коробок. Сколько пар в каждой коробке?",
     "5"),
])
def test_what_was_given_what_is_left_and_equal_parts(asked, comes_to):
    assert shares.answered(asked).split(" = ")[-1] == comes_to


@pytest.mark.parametrize("asked", [
    "У Пети было 50 рублей и 3 друга. Сколько рублей у каждого друга?",
    "Глеб раздал 10 марок 5 друзьям. Сколько марок было у Глеба?",
    "Тренер купил 6 мячей и 18 скакалок. Сколько скакалок у каждого?",
])
def test_what_was_not_parted_equally_is_not_reckoned_so(asked):
    assert shares.answered(asked) is None


def test_equation_must_not_drop_an_unread_sign():
    assert shares.answered("*2x = 8. Чему равен x?") is None


@pytest.mark.parametrize(("asked", "said"), [
    ("-2x = 8. Чему равен x?", "x = -4"),
    ("Чему равно -3 + 5?", "-3 + 5 = 2"),  # (it was 8: the minus was left out)
    ("Чему равно (-3)^2?", "(-3)^2 = 9"),
    ("Чему равно -2^2?", "-2^2 = -4"),
    ("4/(9 - x) = -4. Чему равен x?", "x = 10"),
])
def test_a_number_below_nothing(asked, said):
    assert shares.answered(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("Какой остаток от деления 29 на 8?", "остаток от деления 29 на 8 = 5"),
    ("29 mod 8 = ?", "29 mod 8 = 5"),
    ("Чему равно НОД(48, 36)?", "НОД(48, 36) = 12"),
    ("НОК чисел 6 и 10?", "НОК чисел 6 и 10 = 30"),
    ("Чему равно |-7|?", "модуль (-7) = 7"),
    ("Чему равно abs(3 - 11)?", "abs(3 - 11) = 8"),
    ("Чему равно 6!?", "6! = 720"),
    ("Чему равно log5(125)?", "log5(125) = 3"),
    ("Чему равен логарифм 81 по основанию 3?", "логарифм 81 по основанию 3 = 4"),
    ("Чему равно 3/4 : 1/2?", "(3/4) / (1/2) = 3/2"),
    ("Чему равно 1 1/2 + 2?", "(1 + 1/2) + 2 = 7/2"),
    ("Сократи дробь 14/21?", "14/21 = 2/3"),
    ("Чему равна медиана чисел 8, 1, 3?", "3"),
    ("Найди размах чисел 8, 1, 3?", "8 - 1 = 7"),
    ("Найди среднее чисел 2, 4, 9?", "(2 + 4 + 9) / 3 = 5"),
])
def test_deeds_that_come_of_many_steps(asked, said):
    assert shares.answered(asked) == said


def test_a_long_number_is_whole():
    import math

    said = shares.answered("Чему равно 120!?")
    assert said == f"120! = {math.factorial(120)}"


@pytest.mark.parametrize("asked", [
    "Какая мода чисел 1, 5, 5?",  # (not the median of them)
    "Найди дисперсию чисел 1, 5, 6",
    "Мне уже 20!",
])
def test_a_name_nobody_taught_gets_no_answer(asked):
    assert shares.answered(asked) is None


@pytest.mark.parametrize(("asked", "said"), [
    ("яблоко + 5 = 2. Чему равно яблоко?", "яблоко = -3"),
    ("4/(9 - груша) = -4. Чему равна груша?", "груша = 10"),
    ("Найдите значение x, если (4/(9-(x))) = - 4.", "x = 10"),  # («если» is no name)
])
def test_the_unknown_may_be_called_anything(asked, said):
    assert shares.answered(asked) == said


def test_a_sign_is_what_it_does_and_not_how_it_looks():
    lines = [line for line in (shares._LESSONS / "shares_signs.txt").read_text(
        encoding="utf-8").splitlines() if line and set(line) <= set("0123456789 +-*/()=^")]
    for signs in ("☂♠★☾♣", "*/+-^", ("яблоко", "груша", "слива", "вишня", "арбуз")):
        put = dict(zip("+-*/^", signs, strict=True))

        def written(line, put=put):
            return "".join(f" {put[c]} " if c in put else c for c in line)

        known = shares.Signs.learn(map(written, lines))
        assert known.worth(known.tree(shares.tokens(written("2 * (3 + 4) - 6 / 2 + 2^3")))) == 19
