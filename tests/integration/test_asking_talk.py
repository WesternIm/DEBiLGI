"""Asked by a request, by a line with no end, with things to choose from, from the other side."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.fixture(autouse=True)
def all_on(monkeypatch, tmp_path):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)


async def _talk(tmp_path, said) -> str:
    spec = importlib.util.spec_from_file_location("offline_seed_harness_asking", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    return reply


@pytest.mark.parametrize("said, has", [
    (["Столица Перу Лима.", "Укажите столицу Перу"], "Лима"),
    (["Столица Перу это Лима.", "Какой город столица Перу?"], "Лима"),
    (["Вычислите 14*3-6"], "36"),
    (["14*3-6"], "36"),
    (["Губки относятся к животным.", "Губки относятся к"], "животным"),
    (["Кит живёт в море.", "Определите, где живёт кит"], "в море"),
    (["Айтматов написал повесть.", "Назовите, кто написал повесть"], "Айтматов"),
    (["Дрозд это птица.", "Дрозд это A) рыба B) птица C) зверь"], "B"),
    # from the other side
    (["Тётя подарила Свете шарф.", "Кто получил шарф?"], "Света получила шарф"),
    (["Тётя подарила Свете шарф.", "Что подарили Свете?"], "шарф"),
    (["Дом построен плотником.", "Кто построил дом?"], "Плотник построил дом"),
    (["Аня выше Лены.", "Кто ниже?"], "Лена ниже"),
    (["Лиза жена Олега.", "Кто муж Лизы?"], "Олег муж Лизы"),
    (["Лима это столица Перу.", "Что такое столица Перу?"], "Лима"),
])
async def test_what_was_told_is_found(tmp_path, said, has):
    reply = await _talk(tmp_path, said)
    assert reply and has in reply and "не знаю" not in reply


@pytest.mark.parametrize("said, never", [
    (["Дрозд это птица.", "Что такое птица?"], "дрозд"),
    (["Тётя подарила Свете шарф.", "Что получила тётя?"], "шарф"),
    (["Игорь обещал Свете шарф.", "Что получила Света?"], "шарф"),
    (["Столица Перу Лима.", "Укажите столицу Чили"], "лима"),
    (["Дом построен в лесу.", "Кто построил дом?"], "лес"),
])
async def test_what_was_not_told_is_not_made_up(tmp_path, said, never):
    reply = await _talk(tmp_path, said)
    assert reply is None or never not in reply.casefold() or "не знаю" in reply


@pytest.mark.asyncio
@pytest.mark.parametrize("said, has", [
    (["Курить вредно.", "Что вредно?"], "Курить"),
    (["Диван стоил 20000 рублей.", "Цена снизилась на 5%.", "Сколько стоит диван?"], "19000"),
    (["Решите уравнение 7x - 4 = 3x + 12"], "x = 4"),
    (["Найдите число, если 15% от него равны 6"], "40"),
    (["Врач считает, что кофе вреден.", "Кофе вреден?"], "Врач считает"),
    (["Он врёт, что кофе вреден.", "Кофе вреден?"], "не знаю"),
    (["Как известно, крот живёт в норе.", "Где живёт крот?"], "в норе"),
    (["Хотя крот плохо видит, он живёт в норе.", "Где живёт крот?"], "Крот живёт в норе"),
    (["коля пошёл школа", "Куда пошёл Коля?"], "Наверное, Коля пошёл в школу"),
    (["пёс съел сосиска", "Что съел пёс?"], "Наверное, пёс съел сосиску"),
    # bare logic, in known words and in ones nobody has
    (["Если льёт дождь, тропа мокрая.", "Льёт дождь.", "Тропа мокрая?"], "Тропа мокрая"),
    (["Все дупуре живут в Пайто.", "Тету — дупуре.", "Где живёт Тету?"],
     "Тету живёт в Пайто."),
    (["Все зумбуру едят траву.", "Пелико — зумбуру.", "Что пьёт Пелико?"],
     "Я не знаю, что Пелико пьёт."),
    (["Если принесли винаду, то табличка отмечена куро.", "Принесли винаду.",
      "Табличка отмечена куро?"], "Табличка отмечена куро."),
    (["Рома спит.", "Пришёл Дарбу?"], "Я не знаю, пришёл ли Дарбу."),
    (["Все манпоки любят балпыху.", "Рулас манпок.", "Рулас любит балпыху?"],
     "любит балпыху"),
    (["Тарпуха лежит в шмарнике.", "Шмарник стоит в бурляке.", "Где тарпуха?"], "шмарнике"),
    (["Глеб в театре или в парке.", "Глеб не в театре.", "Где Глеб?"], "Глеб в парке"),
    (["Если Глеб спит, то лампа горит.", "Лампа не горит.", "Глеб спит?"], "Глеб не спит"),
    (["Пёс сидит позади дома.", "Где пёс?"], "позади дома"),
    (["В ведре 12 груш.", "В сарае 5 вёдер.", "Сколько груш в ведре?"], "12 груш"),
])
async def test_worked_out_and_told_of_deeds(tmp_path, said, has):
    assert has in (await _talk(tmp_path, said) or "")
