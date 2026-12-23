"""What a thing is, how it stands beside another and how far a quality goes are kept as they were
said, or not kept at all: never «дом большой» from «дом больше гаража»."""

from dataclasses import replace

import pytest

from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms, said_of_quality
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "CONTENT", "KNOWLEDGE", "ROLES",
                 "FRAGMENTS", "READING", "WHOLE_LINE", "BELIEFS", "CONDITIONS", "PARTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    book = HeardForms(degrees=frozenset({"очень", "более", "менее"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)


def kept(line):
    return [realize_thought(t)[0].text for r in extract_meanings(line, "e", perspective="other")
            for t in r.conclusions]


@pytest.mark.parametrize(("line", "said"), [
    ("Вектор — это математический объект.", ["Вектор математический объект."]),
    ("Скорость — это величина.", ["Скорость величина."]),
    ("Кошка — это животное.", ["Кошка это животное."]),
    ("Плот — это лодка. Это твой плот.", ["Плот лодка.", "Это твой плот."]),
    ("Дом больше.", ["Дом больше."]),
    ("Дом больше гаража.", ["Дом больше гаража."]),
    ("Плотность тела меньше плотности среды.", ["Плотность тела меньше плотности среды."]),
    ("Сын станет выше.", ["Сын станет выше."]),
    ("Тело менее горячее.", ["Тело менее горячее."]),
    # the other side cannot be kept, or who it is told of cannot be told: nothing is
    ("Модуль перемещения меньше или равен длине пути.", []),
    ("Расстояние Омск — Томск составляет примерно 900 км.", []),
    ("Колесо крутится и в то же время движется вперёд.", ["Колесо крутится."]),
    # …and what only looks so stays
    ("Дом больше и крыша новее.", ["Дом больше.", "Крыша новее."]),
    ("Беды это не исправит.", ["Это не исправит беды."]),
    ("Кот пошёл к ней.", ["Кот пошёл к ней."]),
])
def test_what_is_kept_is_what_was_said(line, said):
    assert kept(line) == said


@pytest.mark.parametrize(("told", "asked", "answer"), [
    ("Вася старше Пети", "Кто старше Пети?", "Вася старше Пети."),
    ("Вася старше Пети", "Вася старше Пети?", "Вася старше Пети."),
    ("Вася старше Пети", "Вася старый?", None),
    ("Вася старше Пети", "Кто старше Оли?", None),
    ("Тело менее твёрдое", "Тело твёрдое?", "Тело менее твёрдое."),
    ("Петя очень умный", "Петя умный?", "Петя очень умный."),
    ("Петя умный", "Петя очень умный?", "Петя умный."),
    ("Вектор — это математический объект", "Что такое вектор?", "Вектор математический объект."),
    ("Поезд едет от моря к лесу", "От чего едет поезд?", "Поезд едет от моря."),
    ("Поезд едет от моря к лесу", "К чему едет поезд?", "Поезд едет к лесу."),
])
def test_the_answer_says_no_more_and_no_less(told, asked, answer):
    question, = read_thoughts(asked, perspective="user")
    moves = moves_on_records(question, read_thoughts(told, perspective="user"))
    answers = [realize_thought(t)[0].text for kind, t in moves if kind == "answer"]
    assert (answers[:1] or [None]) == [answer]


def test_words_of_how_far_are_learned_from_talk():
    lines = [["суп", "весьма", "горячий"], ["он", "громко", "поёт"]] * 40
    known = {"весьма", "громко", "суп"}
    assert said_of_quality(lines, known) == {"весьма"}
    assert said_of_quality(lines[:4], known) == frozenset()  # too few to tell


def test_a_book_keeps_them(tmp_path):
    book = replace(HeardForms(), degrees=frozenset({"весьма"}))
    book.save(tmp_path / "b.json.gz")
    assert HeardForms.load(tmp_path / "b.json.gz").degrees == {"весьма"}
