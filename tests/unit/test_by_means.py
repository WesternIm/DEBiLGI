"""What stands in the instrumental: a place of its own, that can be asked about."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def _read(*lines):
    return [t for line in lines for t in read_thoughts(line, perspective="user")]


@pytest.mark.parametrize("line, role, what", [
    ("Папа рубит дрова топором.", "instrumental", "топор"),
    ("Папа рубит дрова острым топором.", "instrumental", "топор"),
    ("Кто рубит дрова топором?", "instrumental", "топор"),
    ("Чем папа рубит дрова?", "instrumental", "что"),
    ("Папа рубит топором.", "direct_object", "топор"),    # the one thing it goes with
    ("Вечером папа рубит дрова.", "manner", "вечером"),
])
def test_it_has_its_place(line, role, what):
    (thought,) = _read(line)
    assert {d.role: d.argument.head.lemma for d in thought.dependencies}[role] == what


@pytest.mark.parametrize("question, answer", [
    ("Чем папа рубит дрова?", "Папа рубит дрова острым топором."),
    ("Кто рубит дрова топором?", "Папа рубит дрова острым топором."),
    ("Что папа рубит топором?", "Папа рубит дрова острым топором."),
    ("Чем папа режет хлеб?", None),
])
def test_it_answers(question, answer):
    known = tuple(_read("Папа рубит дрова острым топором."))
    kind, thought = moves_on_records(_read(question)[0], known)[0]
    said = realize_thought(thought)[0].text if kind == "answer" else None
    assert said == answer


@pytest.mark.parametrize("line", ["Чем больше, тем лучше.", "Чем ты лучше?"])
def test_a_comparison_asks_for_no_means(line):
    assert _read(line) == []


@pytest.mark.parametrize("line, said", [
    ("Лена теперь врач.", "Лена теперь врач."), ("Иногда соколы это лётчики.",
                                                "Соколы иногда лётчики."),
])
def test_when_it_is_so_is_said_before_what_is(line, said):
    assert realize_thought(_read(line)[0])[0].text == said


@pytest.mark.parametrize("line", [
    "Я сто раз проверила замок.", "Тем временем Глеб читал книгу.",
    "Глеб увидел сходство с Римом и пирамидами."])
def test_what_is_no_tool_is_not_taken_for_one(line):
    assert not any(d.role == "instrumental" for t in read_thoughts(line, perspective="user")
                   for d in t.dependencies)
