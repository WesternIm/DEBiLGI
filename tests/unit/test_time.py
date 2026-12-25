"""Units, rounds and the line of time, against the calendar and on things that are made up."""

import random
from datetime import UTC, date, datetime, timedelta

import pytest

from debilgi.reckoning import hours, measures, rounds

_DAYS = "понедельник вторник среда четверг пятница суббота воскресенье".split()
_OF_DAYS = "понедельника вторника среды четверга пятницы субботы воскресенья".split()
_MONTHS = ("января февраля марта апреля мая июня июля августа сентября октября ноября "
           "декабря").split()


def _so(many, one, few, more):
    if many % 10 == 1 and many % 100 != 11:
        return f"{many} {one}"
    return f"{many} {few if many % 10 in (2, 3, 4) and many % 100 not in (12, 13, 14) else more}"


@pytest.mark.parametrize("asked, before, answer", [
    ("Сколько минут в часе?", [], "60"), ("Сколько секунд в 2 часах?", [], "7200"),
    ("Сколько в минуте секунд?", [], "60 секунд."), ("Сколько в 4 часах минут?", [], "240"),
    ("Сколько в классе учеников?", ["В классе 25 учеников."], "25 учеников."),
    ("Сколько дней в 3 неделях?", [], "21"), ("Сколько метров в километре?", [], "1000"),
    ("Что дольше, час или минута?", [], "Час."), ("Что легче, грамм или тонна?", [], "Грамм."),
    ("Сколько дрюмов в бумзе?", ["В бумзе 7 кляпсов.", "В кляпсе 3 дрюма."], "21"),
    ("Что больше, бумза или дрюм?", ["В бумзе 7 кляпсов.", "В кляпсе 3 дрюма."], "Бумза."),
])
def test_units(asked, before, answer):
    assert (measures.answered(asked, before) or "").startswith(answer)


@pytest.mark.parametrize("asked", ["Сколько метров в часе?", "Что дольше, час или метр?",
                                   "Сколько дрюмов в бумзе?", "Час прошёл.", "Сколько тебе лет?"])
def test_units_that_do_not_go_into_each_other(asked):
    assert measures.answered(asked) is None


def test_days_and_dates_against_the_calendar():
    draw = random.Random(3)
    for _ in range(40):
        day, many = draw.randrange(7), draw.randrange(1, 80)
        assert rounds.answered(
            f"Какой день через {_so(many, 'день', 'дня', 'дней')} после {_OF_DAYS[day]}?"
        ).casefold() == f"{_DAYS[(day + many) % 7]}."
        assert rounds.answered(
            f"Какой день был {_so(many, 'день', 'дня', 'дней')} назад?",
            [f"Сегодня {_DAYS[day]}."]).casefold() == f"{_DAYS[(day - many) % 7]}."
        year = draw.choice([2023, 2024, 2028])
        one = date(year, 1, 1) + timedelta(draw.randrange(300))
        two = one + timedelta(draw.randrange(1, 60))
        assert hours.answered(
            f"Сколько дней от {one.day} {_MONTHS[one.month - 1]} {year} до "
            f"{two.day} {_MONTHS[two.month - 1]} {year}?") == (
                f"{_so((two - one).days, 'день', 'дня', 'дней')}." if two.year == year else None)
        now, on = draw.randrange(1440), draw.randrange(1, 600)
        then = (now + on) % 1440
        assert hours.answered(
            f"Сколько времени будет через {_so(on, 'минуту', 'минуты', 'минут')}?",
            [f"Сейчас {now // 60}:{now % 60:02d}."]) == f"{then // 60}:{then % 60:02d}."


def test_a_made_up_round_and_a_row_with_an_end():
    ring = ["После бряка идёт хрюк.", "После хрюка идёт шмяк.", "После шмяка идёт бряк."]
    assert rounds.answered("Что идёт через 10 шагов после бряка?", ring) == "Хрюк."
    assert rounds.answered("Что идёт перед бряком?", ring) == "Шмяк."
    assert rounds.answered("Что идёт перед бряком?", ring[:2]) is None
    assert rounds.answered("Что идёт через 3 шага после бряка?", ring[:2]) is None


@pytest.mark.parametrize("before, asked, answer", [
    (["Урок начался в 8:00."], "Когда начался урок?", "8:00."),
    (["Урок начался в 8:00."], "Когда закончился урок?", None),
    (["Урок начался в 8:00.", "Урок шёл 45 минут."], "Когда закончился урок?", "8:45."),
    (["Рита пришла в 5 часов.", "Тимур пришёл в 7 часов."], "Кто пришёл раньше?", "Рита."),
    (["Рита пришла в 5 часов.", "Тимур пришёл в 7 часов."], "Кто ушёл раньше?", None),
    (["Рита пришла в 5 часов."], "Кто пришёл раньше?", None),
    ([], "Сколько дней от 25 февраля до 3 марта?", None),  # (of which year?)
    ([], "Сколько дней от 30 февраля 2027 до 3 марта 2027?", None),
])
def test_points_and_lengths(before, asked, answer):
    assert hours.answered(asked, before) == answer


def test_the_clock_is_known_only_where_the_zone_is(monkeypatch):
    now = datetime(2026, 12, 24, 20, 30, tzinfo=UTC)
    monkeypatch.delenv(rounds.ENV_ZONE, raising=False)
    assert rounds.by_the_clock(now) == ()
    monkeypatch.setenv(rounds.ENV_ZONE, "Asia/Almaty")
    told = rounds.by_the_clock(now)
    assert rounds.answered("Какой сегодня день недели?", told) == "Пятница."
    assert rounds.answered("Какой день будет завтра?", told) == "Суббота."
    assert hours.answered("Который час?", told) == "1:30."
    assert hours.answered("Который час будет через 3 часа?", told) == "4:30."
    assert hours.answered("Сколько минут от 14:20 до 15:05?", told) == "45 минут."
    monkeypatch.setenv(rounds.ENV_ZONE, "Nowhere/Here")
    assert rounds.by_the_clock(now) == ()
