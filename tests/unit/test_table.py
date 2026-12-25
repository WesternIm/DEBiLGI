"""A game in talk: called to by name, moved by words, left by words, and never in the way."""

import pytest

from debilgi.discord.table import KINDS, Tables, heard


@pytest.mark.parametrize(("line", "meant"), [
    ("Давай сыграем в шахматы", ("зовут", "шахматы")),
    ("Ну давай ещё сыграем в крестики-нолики", ("зовут", "крестики-нолики")),
    ("Сыграем в четыре в ряд?", ("зовут", "четыре в ряд")),
    ("Ты умеешь играть в шахматы?", ("умеет ли", "шахматы")),
    ("Почему ты так пошёл?", ("почему", None)),
    ("Сдаюсь", ("хватит", None)),
])
def test_ways_of_saying_it(line, meant):
    assert heard(line) == meant


@pytest.mark.parametrize("line", [
    "Я вчера играл в шахматы", "Петя любит шахматы", "Шахматы это игра.", "Почему Петя ушёл?",
    "5", "Где кот?", "Петя играет в шахматы с Олей", "Я не хочу играть в шахматы"])
def test_talk_of_a_game_is_no_call_to_it(line):
    assert Tables().said("a", line) is None


def test_a_whole_game_of_rows():
    tables = Tables()
    assert "Ты первый" in tables.said("a", "Сыграем в крестики-нолики?")
    assert "Так нельзя" in tables.said("a", "20")
    said = tables.said("a", "1")
    assert "Мой ход: " in said
    assert "Так нельзя" in tables.said("a", "1")
    for _ in range(5):
        if not tables.plays("a"):
            break
        table = tables._open["a"]
        said = tables.said("a", str(table.game.moves(table.state)[0] + 1))
    assert not tables.plays("a")
    assert "Ты выиграл" not in said


def test_each_has_a_table_of_their_own():
    tables = Tables()
    tables.said("a", "Сыграем в кучки?")
    assert tables.said("b", "1 1") is None
    assert tables.said("a", "1 1").startswith("Мой ход")


def test_talk_goes_on_over_the_board():
    tables = Tables()
    tables.said("a", "Сыграем в кучки?")
    assert tables.said("a", "Где кот?") is None
    assert tables.said("a", "Пете 5 лет, а Оле 7 лет") is None
    assert tables.said("a", "Хватит") == "Хорошо, закончили."
    assert tables.said("a", "1 1") is None


def test_the_other_begins_where_asked():
    tables = Tables()
    tables.said("a", "Сыграем в четыре в ряд?")
    assert tables.said("a", "Ты первый").startswith("Мой ход")


def test_every_game_shows_its_board():
    for name in KINDS:
        assert "```" in Tables().said("a", f"Сыграем в {name}?")
