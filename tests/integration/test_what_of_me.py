"""Questions whose asker is not the one who does it («что мне нравится?»), and saying that such a
thing is not known: from the ear to the mouth."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.mark.parametrize("said, answer", [
    (["Мне нравится чай.", "Что мне нравится?"], "Чай нравится тебе."),
    (["У меня болит нога.", "Что у меня болит?"], "Нога болит у тебя."),
    (["Щас Петя дома.", "Где Петя?"], "Петя дома."),
    (["Окно можно открыть.", "Что можно открыть?"], "Можно открыть окно."),
    (["Хлеб можно купить в магазине.", "Где можно купить хлеб?"],
     "Можно купить хлеб в магазине."),
    (["Кота нельзя трогать.", "Кого нельзя трогать?"], "Нельзя трогать кота."),
    (["Лена взяла книгу.", "Лена пошла в парк.", "Лена оставила книгу.", "Лена пошла в школу.",
      "Где книга?"], "Наверное, книга в парке."),
    (["Все кошки серые. Мурка кошка.", "Мурка серая?"], "Мурка серая."),
    (["Привет", "Что мне нравится?"], "Я не знаю, что нравится тебе."),
    (["Привет", "Что упало?"], "Я не знаю, что упало."),
    (["Привет", "Что купил Петя?"], "Я не знаю, что Петя купил."),
    (["Привет", "Что нужно сделать?"], "Я не знаю, что нужно сделать."),
    (["Привет", "Сколько пирожков можно купить на 90 рублей?"],
     "Я не знаю, сколько пирожков можно купить на 90 рублей."),
    (["Привет", "Можно открыть окно?"], "Я не знаю, можно ли открыть окно."),
    (["Привет", "Маше надо идти домой?"], "Я не знаю, надо ли Маше идти домой."),
    (["Привет", "Почему нельзя курить?"], "Я не знаю, почему нельзя курить."),
    (["Тетрадь стоит 40 рублей.", "Сколько тетрадей можно купить на 100 рублей?"],
     "Можно купить 2 тетради на 100 рублей."),
])
async def test_what_befalls_the_asker(tmp_path, monkeypatch, said, answer):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    spec = importlib.util.spec_from_file_location("offline_seed_harness_of_me", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply == answer
