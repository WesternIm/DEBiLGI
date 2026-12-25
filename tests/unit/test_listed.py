"""Things told one after another, each with its number, and all of them asked of at once."""

import pytest

from debilgi.language import asking, pointed
from debilgi.reckoning import listed

TABLET = ("Вот табличка HT 13: у ka-u-de-ta 5, у te-tu 56, у ru-ma-ta 27, у pa-ta-da 42, "
          "ku-ro 130.")


@pytest.mark.parametrize(("told", "asked", "answer"), [
    (["У Капы 5 мер вина.", "У Паде 2 меры вина."], "Сколько всего мер вина?",
     "5 + 2 = 7 мер вина."),
    (["Вася поймал 3 щуки.", "Рома поймал 4 щуки."], "Сколько щук они поймали вместе?",
     "3 + 4 = 7 щук."),
    (["Бзыри 4, дрюмы 17, кляпсы 9."], "Сколько всего?", "4 + 17 + 9 = 30."),
    # the last is the sum already
    ([TABLET], "Сколько всего?", "5 + 56 + 27 + 42 = 130."),
    # a story, or not of one kind
    (["У Оли 5 яблок.", "Оля съела 2 яблока."], "Сколько всего яблок?", None),
    (["У Оли 5 яблок.", "У Кати 2 груши."], "Сколько всего яблок?", None),
    (["У Оли 5 яблок.", "У Кати 2 яблока.", "Рома съел 1 яблоко."], "Сколько всего яблок?", None),
    (["У Оли 5 кг муки.", "У Кати 200 г муки."], "Сколько всего муки?", None),
    (["У Оли 5 яблок.", "У Кати 2 яблока."], "Сколько яблок у Оли?", None),
])
def test_all_of_a_list(told, asked, answer):
    assert listed.answered(asked, told) == answer


@pytest.mark.parametrize(("asked", "line", "answer"), [
    ("Сколько у te-tu?", TABLET, "у te-tu 56"),
    ("Сколько ku-ro?", TABLET, "ku-ro 130"),
    ("Сколько у me-na?", TABLET, None),
    ("Сколько стоит молоко?", "Цены: хлеб 40, молоко 80, сыр 300.", "молоко 80"),
    ("Сколько груш?", "В сумке: 3 яблока, 5 груш и 12 слив.", "5 груш"),
    ("Сколько лявов?", "Урожай: бызды 17, кумры 8, лявы 33.", "лявы 33"),
    ("Сколько груш у Кати?", "Вот список: у Оли 5, у Кати 56, у Лены 27.", None),
])
def test_whose_number_it_is(asked, line, answer):
    assert pointed.piece(asked, line) == answer


def test_a_line_nobody_knows_a_word_of_is_not_the_answer():
    heard = asking.heard("Переведи si-ma-ro te-ne.", ["Надпись: ku-pa si-ma-ro te-ne."])
    assert heard is None or heard.told is None
