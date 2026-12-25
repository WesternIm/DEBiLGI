"""Sums told in a talk that knows nothing else: all the way from the ear to the mouth
(``DEBILGI_THOUGHT_NUMBERS``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.fixture
def talk(tmp_path, monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    spec = importlib.util.spec_from_file_location("offline_seed_harness_sums", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    return lambda: harness.OfflineChat(tmp_path / "empty.sqlite3")


@pytest.mark.parametrize("said, answer", [
    # the story and its question in one message
    (["У Айдара было 500 тенге. Одна тетрадь стоит 45 тенге. Айдар купил 8 тетрадей. "
      "Сколько тенге осталось у Айдара?"], "140 тенге осталось у Айдара."),
    # what is told beside another heap is no answer to how many
    (["У Инны 8 бусин.", "У Веры на 6 бусин больше.", "Сколько бусин у Веры?"], "У Веры 14 бусин."),
    # a machine that did the work is not the one spoken to
    (["Насос качает 8 литров в минуту.", "Насос работал 7 минут.", "Сколько литров накачал насос?"],
     "Насос накачал 56 литров."),
    (["У Пети было 6 яблок.", "Петя отдал Оле 9 яблок.", "Сколько яблок осталось у Пети?"],
     "Петя не мог отдать Оле 9 яблок."),
    (["F = m * a. m = 5, a = 10. Чему равно F?"], "F = 50"),
    (["а = б + в, как найти б в этой формуле?"], "б = а - в"),
    (["Сколько будет 2.5 * 4?"], "2.5 * 4 = 10"),
    (["3 билета стоят 900 рублей.", "Сколько стоят 2 билета?"], "2 билета стоят 600 рублей."),
    (["В одной коробке 6 яиц.", "Сколько яиц в 4 коробках?"], "24 яйца в 4 коробках."),
    (["Один билет стоит 300 рублей.", "Сколько билетов можно купить на 900 рублей?"],
     "Можно купить 3 билета на 900 рублей."),
    (["Оля купила 3 груши на 6 рублей.", "Сколько груш купила Оля на 6 рублей?"],
     "Оля купила 3 груши на 6 рублей."),
    (["Один билет стоит 300 рублей.", "Сколько стоят 3 хлеба?"],
     "Я не знаю, сколько 3 хлеба стоят."),
    # its own sum it can show the ground of
    (["1 + 3 + 5 + … + 99 = ?", "Почему?"], "1 + 3 + 5 + … + (n * 2 - 1) = n * n; 1 = 1 * 1; "
     "n * n + (n * 2 + 1) = (n + 1) * (n + 1)"),
    (["Сколько будет 1 + 2 + 3 и так до ста?", "А почему?"],
     "1 + 2 + 3 + … + n = (n + n * n) / 2; 1 = (1 + 1 * 1) / 2; "
     "((n + n * n) / 2) + (n + 1) = (n + 1 + (n + 1) * (n + 1)) / 2"),
])
async def test_a_sum_from_the_ear_to_the_mouth(talk, said, answer):
    async with talk() as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply == answer
