"""The agent asked of its own last word, and told that it is wrong: from the ear to the mouth."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.mark.parametrize("said, answer", [
    (["Все волки звери. Рекс волк.", "Рекс зверь?", "Почему ты так думаешь?"],
     "Я помню, что все волки звери. Рекс волк."),
    (["Петя пошёл в парк.", "Где Петя?", "Откуда ты знаешь?"], "Я помню, что Петя пошёл в парк."),
    (["Лена взяла книгу.", "Лена пошла в парк.", "Лена оставила книгу.", "Лена пошла в школу.",
      "Где книга?", "Ты уверен?"], "Я не уверен."),
    (["Петя живёт в Омске.", "Где живёт Петя?", "Откуда ты знаешь?", "Ты уверен?"],
     "Я уверен."),
    (["Все врачи любят кофе. Олег врач.", "Олег любит кофе?", "Нет.", "Олег любит кофе?"],
     "Олег не любит кофе."),
    (["Маша живёт в Омске.", "Где живёт Маша?", "Неверно.", "Маша живёт в Омске?"],
     "Маша не живёт в Омске."),
    (["Петя пошёл в парк.", "Где Петя?", "Да", "Где Петя?"], "Петя в парке."),
])
async def test_of_its_last_word(tmp_path, monkeypatch, said, answer):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    book = HeardForms(holding=frozenset({"уверенный", "думать", "знать"}),
                      asides=frozenset({"наверное"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    spec = importlib.util.spec_from_file_location("offline_seed_harness_own_word", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply == answer
