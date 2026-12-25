"""What came before is only a hunch of the cause: it is asked, and a yes makes it one."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.fixture
async def chat(tmp_path, monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    for flag in ("THINKING", "THINKING_GENERALIZE"):
        monkeypatch.setenv(f"DEBILGI_{flag}", "1")
    book = HeardForms(holding=frozenset({"думать"}), asides=frozenset({"наверное"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    spec = importlib.util.spec_from_file_location("offline_seed_harness_because", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        yield chat


async def test_a_yes_makes_it_the_cause(chat):
    await chat.say("Чайник упал. Чайник не работает.")
    assert await chat.say("Почему чайник не работает?") == (
        "Я не знаю, почему чайник не работает. Может, потому что чайник упал?")
    await chat.say("Да.")
    assert await chat.say("Почему чайник не работает?") == (
        "Чайник не работает, потому что чайник упал.")


_BOTH = "Может, потому что Тимур проспал или потому что Тимур упал?"


async def _late(chat):
    await chat.say("Тимур проспал. Тимур упал. Тимур опоздал.")
    return await chat.say("Почему Тимур опоздал?")


async def test_after_a_no_it_is_not_asked_again(chat):
    assert (await _late(chat)).endswith(_BOTH)
    await chat.say("Нет")
    assert await chat.say("Почему Тимур опоздал?") == "Я не знаю, почему Тимур опоздал."


@pytest.mark.parametrize("answer, then", [
    ("Проспал.", "Тимур опоздал, потому что Тимур проспал."),
    ("Потому что упал", "Тимур опоздал, потому что Тимур упал."),
    ("Да, упал.", "Тимур опоздал, потому что Тимур упал."),
    # which of the two it was, a bare yes does not say
    ("Да.", _BOTH), ("Нет, не упал.", "Может, потому что Тимур проспал?")])
async def test_of_two_things_they_say_which(chat, answer, then):
    await _late(chat)
    await chat.say(answer)
    assert (await chat.say("Почему Тимур опоздал?")).endswith(then)


@pytest.mark.parametrize("told, may", [
    # with others the one went before such a thing, and the other did without it
    ("Оля упала. Оля опоздала. Лёша проспал. Лёша позавтракал.", "Тимур упал"),
    ("Оля проспала. Оля опоздала. Лёша упал. Лёша заплакал.", "Тимур проспал")])
async def test_of_two_things_it_asks_of_what_went_before_it_with_others(chat, told, may):
    await chat.say(told)
    assert (await _late(chat)).endswith(f"Может, потому что {may}?")


async def test_a_no_with_the_cause_is_taken_in(chat):
    await chat.say("Тимур проспал. Тимур опоздал.")
    await chat.say("Почему Тимур опоздал?")
    await chat.say("Нет, потому что автобус сломался.")
    assert await chat.say("Почему Тимур опоздал?") == (
        "Тимур опоздал, потому что автобус сломался.")


@pytest.mark.parametrize("told", [
    "Соседи купили диван. Тимур опоздал.", "Тимур любит рыбу. Тимур опоздал.",
    "Тимур врач. Тимур опоздал.", "Тимур опоздал. Тимур упал."])
async def test_what_has_nothing_to_do_with_it_is_not_asked_of(chat, told):
    await chat.say(told)
    assert await chat.say("Почему Тимур опоздал?") == "Я не знаю, почему Тимур опоздал."


async def test_what_people_named_the_cause_before_is_asked_of_first(chat):
    await chat.say("Света проспала, поэтому Света опоздала.")
    await chat.say("Тимур проспал. Тимур упал. Тимур опоздал.")
    assert (await chat.say("Почему Тимур опоздал?")).endswith("Может, потому что Тимур проспал?")


@pytest.mark.parametrize("told, asked, answer", [
    ("Тимур пошёл на рынок за яблоками.", "Зачем Тимур пошёл на рынок?",
     "Тимур пошёл на рынок за яблоками."),
    ("Ключ это инструмент. Ключ это источник.", "Что такое ключ?",
     "Ключ это инструмент. Ключ это источник."),
    ("Все львы звери. Наша команда называет себя львами.", "Львы люди?",
     "Львы звери. Ваша команда называет себя львами."),
    ("Тимур молчит, потому что Тимур устал.", "Чего молчит Тимур?",
     "Тимур молчит, потому что Тимур устал."),
    ("Света спит.", "Чего боится Тимур?", "Я не знаю, чего Тимур боится."),
    ("Маме нужны очки.", "Что нужно маме?", "Маме нужны очки."),
    ("Маме нужны очки.", "Маме нужен зонт?", "Я не знаю, нужен ли маме зонт."),
])
async def test_what_was_missed_in_talk(chat, told, asked, answer):
    await chat.say(told)
    assert await chat.say(asked) == answer


@pytest.mark.parametrize("told, asked, answer", [
    ("Кошке стало плохо, потому что она съела нитку.", "Почему кошке стало плохо?",
     "Кошке стало плохо, потому что кошка съела нитку."),
    ("Галю уволили, потому что она опоздала.", "Почему Галю уволили?",
     "Галю уволили, потому что Галя опоздала."),
    ("Тимур купил машину, потому что она быстрая.", "Почему Тимур купил машину?",
     "Тимур купил машину, потому что машина быстрая."),
    # either of the two may be meant: it is said as it was written
    ("Тимур ударил Глеба, потому что он устал.", "Почему Тимур ударил Глеба?",
     "Точно не знаю. Ты написал «Тимур ударил Глеба, потому что он устал»."),
])
async def test_who_is_meant_in_the_cause(chat, told, asked, answer):
    await chat.say(told)
    assert await chat.say(asked) == answer


async def test_how_one_became(chat):
    await chat.say("Кошка съела нитку. Потом кошке стало плохо.")
    assert await chat.say("Кому стало плохо?") == "Кошке стало плохо."
    assert (await chat.say("Почему кошке стало плохо?")).endswith(
        "Может, потому что кошка съела нитку?")
