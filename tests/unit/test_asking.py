"""Being asked with no question in the line, and the same thing told from the other side."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import asking, views
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


@pytest.mark.parametrize("text, line, marks", [
    ("Рекс это A) зверь B) птица C) рыба", "Рекс это", ["A)", "B)", "C)"]),
    ("Кто поёт?\nА) кот\nБ) дрозд", "Кто поёт?", ["А)", "Б)"]),
    ("Сколько ног у паука? 1) шесть 2) восемь", "Сколько ног у паука?", ["1)", "2)"]),
])
def test_things_to_choose_from_are_taken_off(text, line, marks):
    left, options = asking.options_of(text)
    assert left == line and [o.mark for o in options] == marks


@pytest.mark.parametrize("text", [
    "Приду в 5) или позже", "Купи хлеб (белый) и сыр", "а) потом расскажу"])
def test_a_bracket_is_no_choice(text):
    assert asking.options_of(text)[1] == ()


@pytest.mark.parametrize("line", ["Купи хлеб", "Позвони 25-10", "Сделай чай", "Набери 44-17"])
def test_a_request_to_do_is_no_question(line):
    asked = asking.heard(line, ["Чай это напиток."])
    assert asked is None or (asked.question is None and asked.told is None)


def test_the_told_line_closes_the_open_one():
    asked = asking.heard("Летучие мыши относятся к", ["Летучие мыши относятся к рукокрылым."])
    assert asked.told.answer == "рукокрылым"
    assert asking.heard("Летучие мыши относятся к", ["Летучие мыши спят днём."]) is None or (
        asking.heard("Летучие мыши относятся к", ["Летучие мыши спят днём."]).told is None)


def _twin(told: str, question: str) -> list[str]:
    asked = read_thoughts(question, perspective="user")
    facts = read_thoughts(told, perspective="user")
    return [", ".join(sorted(f"{d.role}={d.argument.head.lemma}" for d in twin.dependencies))
            for _, twin in views.twins(asked[0], facts)]


@pytest.mark.parametrize("told, question, twin", [
    ("Тётя подарила Свете шарф.", "Кто получил шарф?",
     "direct_object=шарф, subject=света, topic=тётя"),
    ("Света купила шарф у Игоря.", "Кто продал шарф?",
     "direct_object=шарф, indirect_object=света, subject=игорь"),
    # shown on a few doings, it holds for each
    ("Дом построен плотником.", "Кто построил дом?", "direct_object=дом, subject=плотник"),
])
def test_a_fact_is_turned_round(told, question, twin):
    assert _twin(told, question) == [twin]


@pytest.mark.parametrize("told, question", [
    ("Игорь обещал Свете шарф.", "Кто получил шарф?"),   # nobody showed that pair
    ("Света старше Игоря.", "Кто выше?"),
    ("Дом построен в лесу.", "Кто построил дом?"),        # who did it is not told
    ("Кто подарил Свете шарф?", "Кто получил шарф?"),      # asked, not told
])
def test_what_was_not_shown_is_not_turned(told, question):
    assert _twin(told, question) == []


def test_without_a_lesson_nothing_is_turned(monkeypatch, tmp_path):
    monkeypatch.setenv(views.ENV_LESSON, str(tmp_path / "none.txt"))
    assert _twin("Тётя подарила Свете шарф.", "Кто получил шарф?") == []


def test_another_lesson_teaches_another_pair(monkeypatch, tmp_path):
    lesson = tmp_path / "pairs.txt"
    lesson.write_text("Лиса обманула зайца.|Заяц поверил лисе.\n", encoding="utf-8")
    monkeypatch.setenv(views.ENV_LESSON, str(lesson))
    assert _twin("Кот обманул мышь.", "Кто поверил коту?") == [
        "indirect_object=кот, subject=мышь"]
    assert _twin("Тётя подарила Свете шарф.", "Кто получил шарф?") == []


@pytest.mark.parametrize("line", ["Решите неравенство x^2 - 7 < 0", "Упростите (b^2 - 9)/(b + 3)"])
def test_what_is_worked_out_of_signs_is_asked(line):
    assert asking.heard(line).question == line + "?"
