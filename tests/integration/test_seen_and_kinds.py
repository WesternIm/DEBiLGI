"""Who did not see it, what colour one of them is, and a part of what there was."""

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
_SPEC = importlib.util.spec_from_file_location("seed_harness_seen", _PATH)
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)

TALKS = [
    # «не видела» with nothing after it is of what was told just before
    (["Тимур спрятал флейту в чулан.", "Жанна была в саду и не видела.",
      "Жанна знает, где флейта?"], "Жанна не знает, где флейта."),
    (["Тимур спрятал флейту в чулан. Жанна вышла из дома и не видела.",
      "Жанна знает, где флейта?"], "Жанна не знает, где флейта."),
    (["Тимур спрятал флейту в чулан.", "Жанна не видела, куда Тимур спрятал флейту.",
      "Жанна знает, где флейта?"], "Жанна не знает, где флейта."),
    (["Тимур спрятал флейту в чулан.", "Жанна это видела.", "Жанна знает, где флейта?"],
     "Жанна знает, где флейта."),
    (["Тимур спрятал флейту в чулан.", "Жанна вышла из дома.", "Жанна знает, где флейта?"],
     "Жанна знает, где флейта."),
    # a colour is asked of: what it is does not answer
    (["Герман лебедь.", "Какого цвета Герман?"], "Я не знаю, какого цвета Герман."),
    (["Герман лебедь.", "Какого размера Герман?"], "Я не знаю, какого размера Герман."),
    (["Лили лебедь.", "Лили белая.", "Герман лебедь.", "Какого цвета Герман?"],
     "Наверное, Герман белый."),
    (["Лили лебедь.", "Лили большая.", "Герман лебедь.", "Какого цвета Герман?"],
     "Я не знаю, какого цвета Герман."),
    (["Лили лебедь.", "Лили белая.", "Герман волк.", "Какого цвета Герман?"],
     "Я не знаю, какого цвета Герман."),
    (["Вороны чёрные.", "Клара — ворона.", "Какого цвета Клара?"], "Наверное, Клара чёрная."),
    # a part of what there was by then
    (["У Марата было 80 рублей.", "Марат потратил четверть.",
      "Сколько рублей осталось у Марата?"], "80 * (1 - 0,25) = 60"),
    (["Было 80 рублей.", "Потратил половину.", "Сколько осталось?"],
     "80 * (1 - 0,5) = 40"),
    # a doing people seldom tell with a thing it is done to is of the thing named
    (["Все колокола поют.", "Гранат это колокол.", "Гранат поёт?"], "Гранат поёт."),
    (["Who ate the fish?"], None),
    (["У Марата было 7 яблок.", "Марат съел половину.", "Сколько яблок осталось у Марата?"],
     "7 * (1 - 0,5) = 3,5"),
    (["У Марата было 8 яблок.", "Марат съел половину торта.",
      "Сколько яблок осталось у Марата?"], None),
]


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("talk,answer", TALKS)
async def test_talk(tmp_path, talk, answer):
    async with harness.OfflineChat(tmp_path / "seen.sqlite3") as chat:
        for line in talk:
            said = await chat.say(line)
    assert said == answer


async def test_a_second_question_is_not_the_first_one_again(tmp_path, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TIME", "0")
    async with harness.OfflineChat(tmp_path / "second.sqlite3") as chat:
        first = await chat.say("Какой день после вторника?")
        second = await chat.say("Какой месяц после марта?")
    assert "вторника" in first
    assert "вторника" not in second and "Что месяц" not in second and "не знаю" in second
