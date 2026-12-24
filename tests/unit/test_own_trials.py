"""What it can do it finds out by doing it."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import own_trials
from debilgi.language.generative_planner import _in_signs
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("asked, begins", [
    ("Ты умеешь считать?", "Да. Проверил себя: «Сколько будет 2 + 3?», вышло «2 + 3 = 5»."),
    ("Умеешь складывать?", "Да."),
    ("Ты можешь решить уравнение?", "Да."),
    ("Ты умеешь делать выводы?", "Да."),
    ("Ты понимаешь китайский?", "Нет, пока не умею."),
])
def test_it_tries_and_tells(asked, begins):
    assert own_trials.answered(asked, _in_signs).startswith(begins)


@pytest.mark.parametrize("asked", [
    "Ты умеешь летать?",  # not on the list: it does not know of itself
    "Петя умеет считать?", "Ты меня понимаешь?", "Сколько будет 2 + 3?", "Ты умеешь считать.",
])
def test_nothing_is_said_of_what_was_not_tried(asked):
    assert own_trials.answered(asked, _in_signs) is None


def test_it_says_no_once_it_can_no_longer():
    said = own_trials.answered("Ты умеешь считать?", lambda asked, told: None)
    assert said.startswith("Нет, пока не умею.")


def _so(line):
    return [(t.clause_kind, [(d.role, d.argument.head.lemma, len(d.argument.modifiers))
                             for d in t.dependencies]) for t in read_thoughts(line)]


def test_a_small_word_only_leads_in():
    assert _so("а что такое любовь?") == _so("Что такое любовь?") != []


def test_one_is_the_other():
    assert _so("Дружба это чувство.") == [
        ("statement", [("subject", "дружба", 0), ("predicate_complement", "чувство", 0)])]


@pytest.mark.parametrize("asked", ["что такое любовь", "где кит", "где лев", "кто пришёл"])
def test_a_question_needs_no_mark(asked):
    told = read_thoughts(asked)
    assert len(told) == 1 and told[0].clause_kind == "question" and told == read_thoughts(
        asked + "?")


@pytest.mark.parametrize("said", ["кит в море", "когда придёт Оля, поедим", "дом стоит"])
def test_no_question_is_heard_where_none_is_asked(said):
    assert not [t for t in read_thoughts(said) if t.clause_kind == "question"]
