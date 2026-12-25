"""A told scene in talk: what follows of it, who «он» is by what happened, counts on cells; and
what the agent says of itself, which its developers told it, whatever a person says it is."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.fixture
async def chat(tmp_path, monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    for flag in ("THINKING", "THINKING_GENERALIZE"):
        monkeypatch.setenv(f"DEBILGI_{flag}", "1")
    spec = importlib.util.spec_from_file_location("offline_seed_harness_scene", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        yield chat


@pytest.mark.parametrize("talk, answer", [
    (["Чемодан не влезает в шкаф, потому что он слишком маленький.", "Кто маленький?"], "шкаф"),
    (["Чемодан не влез в шкаф. Он слишком большой.", "Кто большой?"], "чемодан"),
    (["Ваня не обогнал Петю, потому что он быстрый.", "Кто быстрый?"], "петя"),
    (["Ваня ударил Петю, потому что он злой.", "Кто злой?"], "не знаю"),
    (["Лену уволили, потому что она опоздала.", "Кто опоздал?"], "лена"),
    (["Ключ в сумке.", "Аня унесла сумку на кухню.", "Ключ на кухне?"], "ключ на кухне"),
    (["Кляпс левее зумрика. Зумрик левее бурляка.", "Что между кляпсом и бурляком?"], "зумрик"),
    (["Кухня 5 на 2 метра.", "Какая площадь кухни?"], "5 * 2 = 10"),
    (["Ты бот?"], "я бот"),
    (["Ты человек.", "Ты человек?"], "я не человек"),
    (["Ты любишь пиво?"], "не знаю"),
    (["Ты умеешь считать?"], "вышло «2 + 3 = 5»"),
])
async def test_talk(chat, talk, answer):
    for line in talk:
        said = await chat.say(line, reply=line == talk[-1])
    assert answer in (said or "").casefold()
