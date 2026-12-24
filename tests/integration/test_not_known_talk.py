"""What the agent does not know is said as it was asked, and the answer to it is taken in."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.clarification_policy import requests_word_definition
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
    spec = importlib.util.spec_from_file_location("offline_seed_harness_not_known", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        yield chat


@pytest.mark.parametrize("asked, unknown", [
    ("Что такое гравий?", "Я не знаю, что такое гравий."),
    ("Что такое сладкая вата?", "Я не знаю, что такое сладкая вата."),
    ("Кто такие суслики?", "Я не знаю, кто такие суслики."),
])
async def test_it_is_said_as_it_was_asked(chat, asked, unknown):
    assert (await chat.say(asked)).startswith(unknown)


async def test_a_new_question_is_not_the_old_one_again(chat):
    await chat.say("Что такое гравий?")
    assert (await chat.say("Что такое печаль?")).startswith("Я не знаю, что такое печаль.")


@pytest.mark.parametrize("asked, told, answer", [
    ("Что такое гравий?", "Это камни.", "Гравий это камни."),
    ("Кто такие суслики?", "Звери.", "Суслики звери."),
    ("Где живёт Тимур?", "В Самаре.", "Тимур живёт в Самаре."),
    ("Чем Тимур красит забор?", "Кистью.", "Тимур красит забор кистью."),
    ("Кто красит забор?", "Тимур.", "Тимур красит забор."),
    ("Когда приедет Тимур?", "Завтра.", "Тимур приедет завтра."),
    ("Когда приедет Тимур?", "В пятницу.", "Тимур приедет в пятницу."),
    ("Сколько лет Тимуру?", "Десять.", "Тимуру десять лет."),
    ("Сколько у Тимура кошек?", "Три.", "У Тимура три кошки."),
    ("Сколько стоит хлеб?", "40 рублей.", "Хлеб стоит 40 рублей."),
    ("Как зовут кота?", "Барсик.", "Кота зовут Барсик."),
    ("Почему Тимур плачет?", "Потому что он упал.", "Тимур плачет, потому что Тимур упал."),
    ("Почему Тимур плачет?", "Он упал.", "Тимур плачет, потому что Тимур упал."),
    ("Зачем Тимур поехал в Омск?", "Чтобы учиться.", "Тимур поехал в Омск, чтобы учиться."),
])
async def test_the_answer_to_it_is_taken_in(chat, asked, told, answer):
    # (with nothing heard yet at all, it does not say what it does not know)
    for line in ("Света пьёт чай.", asked, told):
        await chat.say(line)
    assert await chat.say(asked) == answer


@pytest.mark.parametrize("asked", ["Кто красит забор?", "Когда приедет Тимур?", "Как зовут кота?",
                                   "Почему Тимур плачет?", "Сколько у Тимура кошек?"])
@pytest.mark.parametrize("told", ["Не знаю.", "Привет.", "Ладно."])
async def test_what_answers_nothing_is_no_answer(chat, asked, told):
    for line in ("Света пьёт чай.", asked, told):
        await chat.say(line)
    assert (await chat.say(asked)).startswith("Я не знаю")


async def test_a_nightmare_paints_no_fence(chat):
    for line in ("Кто красит забор?", "Кошмар."):
        await chat.say(line)
    assert (await chat.say("Кто красит забор?")).startswith("Я не знаю")


def test_saying_it_is_not_known_asks_for_no_definition():
    assert not requests_word_definition("Я не знаю, что такое гравий. Ты знаешь?")
    assert requests_word_definition("Привет. Что такое гравий?")


@pytest.mark.parametrize("asked", ["Точно?", "Правда?"])
async def test_how_sure_it_is_may_be_asked_in_a_word(chat, asked):
    for line in ("Тимур живёт в Самаре.", "Где живёт Тимур?"):
        await chat.say(line)
    assert await chat.say(asked) == "Я уверен."


async def test_a_name_says_who_that_is(chat):
    await chat.say("Моего пса зовут Тузик.")
    assert await chat.say("Кто такой Тузик?") == "Твоего пса зовут Тузик."
