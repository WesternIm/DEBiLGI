"""Everyday talk with the books the bot comes with: nothing here is set up for it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.mark.parametrize("said, answer", [
    # what sort of quality is asked for
    (["Вороны чёрные.", "Карлуша ворона.", "Карлуша белая.", "Какого цвета Карлуша?"],
     "Карлуша белая."),
    (["Барсик рыжий.", "Барсик добрый.", "Какого цвета Барсик?"], "Барсик рыжий."),
    (["Рома добрый.", "Какого цвета Рома?"], "Я не знаю, какого цвета Рома."),
    # a word in other letters is a thing like any other, and keeps its letters
    (["Я купил iPhone.", "Что я купил?"], "Ты купил iPhone."),
    (["Петя играет в Minecraft.", "Во что играет Петя?"], "Петя играет в Minecraft."),
    (["Discord не работает.", "Discord работает?"], "Discord не работает."),
    (["iPhone упал.", "Что упало?"], "iPhone упал."),
    (["ВОЗ находится в Женеве.", "Где находится ВОЗ?"], "ВОЗ находится в Женеве."),
    # what one told of oneself is thought over as what is told of others
    (["Я люблю сыр и хлеб.", "Что я люблю?"], "Ты любишь сыр и хлеб."),
    (["Я сплю на диване.", "На чём я сплю?"], "Ты спишь на диване."),
    (["Я люблю кофе.", "Нет, я люблю чай.", "Что я люблю?"], "Ты любишь чай."),
    # when: by what it was after
    (["Рома пьёт чай после обеда.", "Когда Рома пьёт чай?"], "Рома пьёт чай после обеда."),
    (["Рома спит в комнате.", "Когда спит Рома?"], "Я не знаю, когда Рома спит."),
    # what a thing is
    (["Рысь это хищник.", "Что такое рысь?"], "Рысь это хищник."),
    (["Рекс волк.", "Кто такой Рекс?"], "Рекс волк."),
    (["Что такое виртуальное адресное пространство?"],
     "Я не знаю, что такое виртуальное адресное пространство. Ты знаешь?"),
    # where one is after a doing
    (["Глеб пошёл в палатку.", "Глеб пошёл к реке.", "Где Глеб?"], "Глеб у реки."),
    (["Катя поехала к бабушке.", "Где Катя?"], "Наверное, Катя у бабушки."),
    # a state told in one short word, and a chain of «if»
    (["Токен просрочен.", "Токен просрочен?"], "Токен просрочен."),
    (["Если токен просрочен, сервер возвращает ошибку.",
      "Если сервер возвращает ошибку, клиент повторяет запрос.", "Токен просрочен.",
      "Клиент повторяет запрос?"], "Клиент повторяет запрос."),
    # a doing nobody taught, before «осталось»: supposed, and said so
    (["У Пети было 10 писем.", "Петя отправил 4 письма.", "Сколько писем осталось у Пети?"],
     "Наверное, 6 писем осталось у Пети."),
    (["x = 5.", "y = x + 3.", "Чему равно y?"], "y = 8"),
])
async def test_an_everyday_question_is_answered(tmp_path, monkeypatch, said, answer):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)  # nothing of its own learned yet
    spec = importlib.util.spec_from_file_location("offline_seed_harness_everyday", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply == answer
