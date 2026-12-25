"""Finding the place a question is about, and taking the asked piece out of it."""

import pytest

from debilgi.language import pointed

LINES = (
    "Купец Ерофей Лапшин построил мельницу в 1874 году.",
    "Она молола зерно для семи окрестных деревень.",
    "Озеро у посёлка достигает в глубину 212 метров.",
    "Летом туда приезжают гости из Самары.",
)


@pytest.mark.parametrize("question,at", [
    ("Когда построили мельницу?", 0),
    ("Для скольких деревень мельница молола зерно?", 1),
    ("Какова глубина озера?", 2),
    ("Откуда летом приезжают гости?", 3),
])
def test_the_place_is_found_by_its_rare_words(question, at):
    assert pointed.best(question, LINES)[0] == at


@pytest.mark.parametrize("question,at,piece", [
    ("В каком году построили мельницу?", 0, "в 1874 году"),
    ("Кто построил мельницу?", 0, "Купец Ерофей Лапшин"),
    ("Для скольких деревень она молола зерно?", 1, "семи окрестных деревень"),
    ("Сколько метров в глубину озеро?", 2, "212 метров"),
    ("Откуда приезжают гости?", 3, "из Самары"),
    # what kind of thing is wanted is not told by the question
    ("Зачем построили мельницу?", 0, None),
    # there are no roubles
    ("Сколько рублей стоила мельница?", 0, None),
])
def test_the_asked_piece(question, at, piece):
    assert pointed.piece(question, LINES[at]) == piece


def test_of_two_that_may_be_it_none_is_taken():
    line = "Лапшин родился в 1840 году и умер в 1901 году."
    assert pointed.piece("Когда жил Лапшин?", line) is None


def test_a_line_read_with_a_word_left_out_is_not_understood_whole(monkeypatch):
    from debilgi.config import THOUGHT_FLAGS

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    assert pointed.understood("Вася ел суп.")
    assert not pointed.understood("Вася, флурбая крындик и шмындик, ел вчера у нас суп.")


@pytest.mark.parametrize("question, line, clear", [
    ("Укажите столицу Италии?", "Столица Франции Париж.", None),
    ("Где Петя?", "Петя любит чай.", None),
    ("Что включает в себя каждый пакет в режиме без установления соединения?",
     "В режиме без установления соединения каждый пакет содержит полную адресную информацию.",
     False),
])
def test_a_short_line_said_all_it_says(monkeypatch, question, line, clear):
    from debilgi.config import THOUGHT_FLAGS
    from debilgi.language import pointed

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    found = pointed.perhaps(question, ["Коты спят.", line])
    assert found == (None if clear is None else (line, clear))
