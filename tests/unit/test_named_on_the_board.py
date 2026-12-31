"""A line that only says «она» is answered from by name, and a title is of one kind with its name."""

import pytest

from debilgi.config import THOUGHT_MEASURED, apply_thought_profile
from debilgi.language import thought_board, who_it_is

TOLD = ("Врач Ирина Орлова осмотрела больного Павла Тихонова в понедельник. "
        "Она выписала ему таблетки и велела прийти через неделю.")


@pytest.fixture
def whole(monkeypatch):
    import os

    before = dict(os.environ)
    monkeypatch.setenv("DEBILGI_THOUGHT", "whole")
    apply_thought_profile()
    yield
    for name in set(os.environ) - set(before):
        del os.environ[name]


def test_who_she_is():
    assert [(m.word, m.who) for m in who_it_is.meant(TOLD)] == [
        ("Она", "орлов"), ("ему", "тихонов")]


def test_the_board_says_her_name_and_shows_the_line_as_written(whole):
    found = thought_board.look("Кто выписал таблетки?", (TOLD,))
    assert found is not None and found.text == "Орлова"
    assert found.source.startswith("Она выписала")


def test_whole_is_all_and_the_measured(whole):
    import os

    assert all(os.environ[f"DEBILGI_THOUGHT_{flag}"] == "1" for flag in THOUGHT_MEASURED)
    assert "DEBILGI_THOUGHT_TURN_SCOPE" not in os.environ


def test_he_in_a_question_is_the_one_spoken_of(whole):
    told = (TOLD + " Павел пропустил приём, потому что уехал к сестре в Рязань.",
            "Кто выписал таблетки?")
    assert thought_board.look("Куда он уехал?", told).text == "в Рязань"
    # «его» of the question itself is left as it is
    own = "Сколько учеников старого мастера и его сына уехали?"
    assert who_it_is.asked_of(own, told) == own


def test_a_stop_is_by_its_word():
    from debilgi.language.unread_parts import sentences_of

    assert sentences_of("Его звали композитором . В монографии сказано иначе.Потом забыли.") == (
        "Его звали композитором.", "В монографии сказано иначе.", "Потом забыли.")


def test_a_question_with_words_of_the_quoted_line_is_a_question(whole):
    from debilgi.language.dialogue_acts import analyze_turn_form

    shown = "Точно не знаю. Ты написал «Кости похожи на кости млекопитающих, их скелет легче»."
    form = analyze_turn_form("на что похожи их кости?", follows_bot=True, previous_bot_text=shown)
    assert form.kind == "question"


def test_whose_it_is_is_told_by_what_is_found(whole):
    told = ("У всех птиц кости трубчатые, а у пингвинов они похожи на кости млекопитающих.",)
    first = who_it_is.asked_of("На что похожи их кости?", told)
    second = who_it_is.asked_of("На что похожи их кости?", told, other=True)
    assert first != second
    assert "млекопитающих" in thought_board.look("На что похожи их кости?", told).text


CARD = """Морж живёт на севере у холодного моря, спит на льду и ныряет за едой на самое дно.
Главное о звере
Класс: млекопитающие
Отряд: хищные
Длина тела: от 40 до 120 сантиметров
Вес: от 1 до 37 килограммов в зависимости от вида
Окрас: чёрная спина, белый живот. Птенцы серые."""


def test_each_line_of_a_card_is_its_own(whole):
    found = thought_board.look("какой вес?", (CARD,))
    assert (found.text, found.source) == (
        "от 1 до 37 килограммов", "Вес: от 1 до 37 килограммов в зависимости от вида")


def test_a_line_that_is_only_full_goes_on():
    from debilgi.language.pages import entries

    sheet = "Утром к маяку на мысе пришли\nПётр и Мария, чтобы зажечь\nбольшой фонарь."
    assert entries(sheet) == [sheet]
    assert entries("Хлеб\nМолоко\nСыр и ещё очень много всего") == [
        "Хлеб", "Молоко", "Сыр и ещё очень много всего"]
