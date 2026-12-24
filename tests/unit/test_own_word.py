"""What the agent knows of its own last word (``language/own_word.py``)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms, own_word
from debilgi.language.heard_forms import HeardForms, line_tokens
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    book = HeardForms(holding=frozenset({"уверенный", "думать", "знать", "решить", "взять"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)


def test_words_a_thought_is_told_after_are_counted():
    lines = ["Думаю, что он дома.", "Я уверен, что это так."] * 20 + [
        "Я сплю.", "Главное, что все живы."] * 20
    held = own_word.learn_holding(map(line_tokens, lines))
    assert "думать" in held and "уверенный" in held
    assert "спать" not in held and "главный" not in held


@pytest.mark.parametrize("line, asked", [
    ("Ты уверен?", own_word.SURE),
    ("Почему ты так думаешь?", own_word.WHY),
    ("Откуда ты знаешь?", own_word.WHY),
    ("А ты точно уверен?", own_word.SURE),
    ("С чего ты это взял?", own_word.WHY),
    ("Почему ты молчишь?", None),
    ("Что ты думаешь?", None),
    ("Ты знаешь Петю?", None),
    ("Почему ты взял яблоко?", None),
    ("Я уверен.", None),
])
def test_what_is_asked_of_its_last_word(line, asked):
    assert own_word.asked_of_it(line) == asked


@pytest.mark.parametrize("marks, way", [
    (("answer_on:x",), own_word.TOLD),
    (("answer_on:x", "rule:applied"), own_word.RULE),
    (("answer_on:x", "rule:applied", "guess"), own_word.FOLLOWS),
    (("answer_on:x", "rule:applied", "guess", "way:rule"), own_word.RULE),
    (("answer_on:x", "reckoned"), own_word.RECKONED),
    (("written:2 + 2 = 4",), own_word.RECKONED),
    (("carried_from:x", "guess"), own_word.CARRIED),
    (("message:1",), None),
])
def test_by_which_way_an_answer_came(marks, way):
    assert own_word.way_of(marks) == way


@pytest.mark.parametrize("text, so", [
    ("Да", True), ("Верно.", True), ("Да, он там.", True), ("Нет", False), ("Неправда!", False),
    ("Нет, Петя дома.", False), ("Не так", False), ("Да?", None), ("Нет хлеба", None),
    ("Петя дома.", None), ("Не знаю", None),
])
def test_a_yes_or_a_no_to_it(text, so):
    assert own_word.yes_or_no(text) is so


def test_an_answer_is_said_as_surely_as_its_way_has_earned():
    (claim,) = read_thoughts("Олег любит кофе.")
    claim = replace(claim, evidence=("answer_on:x", "rule:applied"))
    often_wrong = (("rule", (3, 3, 0)),)
    doubted = own_word.as_sure(claim, "rule", often_wrong, "наверное")
    assert {"guess", "hedge:наверное"} <= set(doubted.evidence)
    assert own_word.way_of(doubted.evidence) == "rule"
    assert own_word.as_sure(claim, "rule", (("rule", (6, 1, 0)),), "наверное") is claim
    assert own_word.as_sure(claim, "rule", (), "наверное") is claim
    # what was told is told, however the other answers fared
    assert own_word.as_sure(claim, "told", (("told", (0, 9, 0)),), "наверное") is claim
    held = own_word.as_sure(doubted, "rule", (("rule", (12, 0, 0)),), "наверное")
    assert "guess" not in held.evidence


def test_what_was_mostly_wrong_is_not_said():
    (claim,) = read_thoughts("Олег любит кофе.")
    claim = replace(claim, evidence=("answer_on:x", "rule:applied"))
    assert own_word.not_worth_saying(claim, (("rule", (0, 3, 0)),))
    assert not own_word.not_worth_saying(claim, (("rule", (0, 2, 0)),))
    assert not own_word.not_worth_saying(
        replace(claim, evidence=("answer_on:x",)), (("told", (0, 9, 0)),))


def test_what_came_of_its_answers():
    (park,) = read_thoughts("Петя в парке.")
    (home,) = read_thoughts("Петя дома.")
    answers = [("1", 7, "follows", park), ("3", 7, "told", home), ("5", 7, "rule", park)]
    turns = [("2", 7, "Нет."), ("4", 8, "Нет."), ("6", 7, "А где Оля?")]
    outcomes = own_word.came_out(answers, turns, [("7", park)], lambda a, b: a == b)
    assert [so for _, _, so in outcomes] == [False, None, True]
    assert own_word.tally(outcomes) == (
        ("follows", (0, 1, 0)), ("rule", (1, 0, 0)), ("told", (0, 0, 1)))


def test_a_form_of_two_words_is_of_the_one_people_say(monkeypatch):
    monkeypatch.setattr(heard_forms, "heard", lambda: HeardForms(said={"парк": 90, "парка": 20}))
    (thought,) = read_thoughts("Петя в парке.")
    assert next(d.argument.head.lemma for d in thought.dependencies
                if d.role == "location") == "парк"
