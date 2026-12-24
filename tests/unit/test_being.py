"""Lines that name no doing: where, when, at whom and how (``DEBILGI_THOUGHT_BEING``)."""

import re

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.being import asked_whole, whether
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def said(line):
    return [realize_thought(t)[0].text for t in read_thoughts(line, perspective="other")]


def answers(told, asked):
    facts = tuple(t for line in re.split(r"(?<=\.)\s+", told)
                  for t in read_thoughts(line, perspective="user"))
    question, = read_thoughts(asked, perspective="user")
    return [realize_thought(t)[0].text
            for kind, t in moves_on_records(question, facts, single=frozenset())
            if kind in {"answer", "guess", "conflict"}]


@pytest.mark.parametrize("line, words", [
    ("Соня дома.", ["Соня дома."]),
    ("щас Соня дома", ["Соня дома."]),
    ("Соня ща дома", ["Соня дома."]),
    ("На столе ваза.", ["Ваза на столе."]),
    ("Гараж рядом с домом.", ["Гараж рядом с домом."]),
    ("Мы на чёрном море.", ["Мы на чёрном море."]),
    ("У моего брата новая машина.", ["У моего брата новая машина."]),
    ("У меня нет кота.", ["У меня нет кота."]),
    ("У Пети не было денег.", ["У Пети не было денег."]),
    ("На полке нет книг.", ["На полке нет книг."]),
    ("В субботу концерт.", ["Концерт в субботу."]),
    ("Завтра у нас экзамен.", ["Завтра у нас экзамен."]),
    ("Оля вчера была в школе.", ["Оля вчера была в школе."]),
    ("Мне холодно.", ["Мне холодно."]),
    ("Вчера было жарко.", ["Вчера было жарко."]),
    ("Кошка под столом, а собака за дверью.", ["Кошка под столом.", "Собака за дверью."]),
    ("Мама и папа дома.", ["Мама дома.", "Папа дома."]),
    ("Где ключи?", ["Где ключи?"]),
    ("У кого есть собака?", ["У кого есть собака?"]),
    ("У меня есть кот, а у вас есть животные?", ["У меня есть кот.", "У вас есть животные?"]),
])
def test_a_line_without_a_doing_is_read_and_said(line, words):
    assert said(line) == words


@pytest.mark.parametrize("line", [
    "Скоро на сцену.", "Книгу на стол.", "Вечером домой.", "Спокойной ночи.", "Крыша дома.",
    "Удачи на экзамене!", "В чём проблема?",
])
def test_what_says_no_such_thing_is_not_made_one(line):
    assert said(line) == []


@pytest.mark.parametrize("told, asked, expected", [
    ("Ключи на полке.", "Где ключи?", ["Ключи на полке."]),
    ("Соня не дома.", "Соня дома?", ["Соня не дома."]),
    ("Собрание в четверг.", "Когда собрание?", ["Собрание в четверг."]),
    ("Глебу скучно.", "Кому скучно?", ["Глебу скучно."]),
    ("В подвале темно.", "Где темно?", ["В подвале темно."]),
    ("В холодильнике нет молока.", "В холодильнике есть молоко?",
     ["В холодильнике нет молока."]),
    ("У Глеба нет машины.", "Что есть у Глеба?", []),
    ("У Глеба была машина.", "У Глеба есть машина?", []),
    ("Ваза на столе. Ваза на окне.", "Где ваза?", ["Ваза на окне."]),
    ("Если на улице холодно, Глеб надевает шапку. На улице холодно.", "Что надевает Глеб?",
     ["Глеб надевает шапку."]),
])
def test_what_was_told_so_answers(told, asked, expected):
    assert answers(told, asked) == expected


def test_words_read_back_are_the_thought():
    from debilgi.language.being import says_it

    thought, = read_thoughts("Глебу скучно.", perspective="self")
    assert says_it(thought, "Глебу скучно.")
    assert not says_it(thought, "Глебу не скучно.")


def test_off_such_a_line_is_not_read(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_BEING", "0")
    assert said("Глебу скучно.") == []


@pytest.mark.parametrize("asked, words", [
    ("Петя дома?", "дома ли Петя"),
    ("Вчера было жарко?", "было ли вчера жарко"),
    ("Ваза на столе?", "на столе ли ваза"),
    ("У Пети есть кот?", "есть ли у Пети кот"),
    ("Глебу скучно?", "скучно ли Глебу"),
])
def test_what_is_not_known_is_the_question_retold(asked, words):
    assert whether(asked_whole(asked)) == words


def test_other_questions_have_their_own_ways():
    assert asked_whole("Кто ест рыбу?") is None
    assert whether(asked_whole("Кому скучно?")) is None  # its own words say what is asked


@pytest.mark.parametrize("told, asked, expected", [
    ("Я сейчас на работе.", "Где я?", "Ты на работе."),
    ("Я дома.", "Я на работе?", "Ты дома."),
    ("Кот под столом.", "Кот на столе?", "Кот под столом."),
    ("Вчера было жарко.", "Вчера было холодно?", "Вчера было жарко."),
])
def test_where_one_is_keeps_its_own_form(told, asked, expected):
    assert answers(told, asked) == [expected]


def test_how_it_was_is_not_asked_of_the_one_spoken_to():
    from debilgi.language.structured_utterance import analyze_structured_utterance

    def left_out(line):
        return analyze_structured_utterance(line).clauses[-1].implicit_subject

    assert left_out("Вчера было жарко?") is None
    assert left_out("Ходил вчера гулять?") == "addressee"
