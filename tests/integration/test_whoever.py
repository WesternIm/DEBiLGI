"""«Кто …, тот …»: a rule with nobody named in it, and what cannot all be."""

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
_SPEC = importlib.util.spec_from_file_location("seed_harness_whoever", _PATH)
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)

TALKS = [
    (["Кто не работает, тот не ест.", "Тимур не работает.", "Тимур ест?"], "Тимур не ест."),
    (["Все, кто спит, молчат.", "Жанна спит.", "Жанна молчит?"], "Жанна молчит."),
    (["Все, кто спит, молчат.", "Жанна не молчит.", "Жанна спит?"], "Жанна не спит."),
    # the other way round nothing follows
    (["Все, кто спит, молчат.", "Жанна молчит.", "Жанна спит?"], "Я не знаю, спит ли Жанна."),
    (["Каждый, кто сдал экзамен, получил диплом.", "Жанна сдала экзамен.",
      "Жанна получила диплом?"], "Жанна получила диплом."),
    (["Тимур любит всех, кто поёт.", "Марат поёт.", "Тимур любит Марата?"],
     "Тимур любит Марата."),
    # «только» is the way back, and no more than that
    (["Только тот, кто сдал экзамен, получил диплом.", "Марат не сдал экзамен.",
      "Марат получил диплом?"], "Марат не получил диплом."),
    (["Только тот, кто сдал экзамен, получил диплом.", "Марат сдал экзамен.",
      "Марат получил диплом?"], "Я не знаю, получил ли Марат диплом."),
    (["Кто не бумсит, тот не кляпит.", "Тимур не бумсит.", "Тимур кляпит?"],
     "Тимур не кляпит."),
    # whichever way it is
    (["Если Тимур поёт, то Марат спит.", "Если Тимур не поёт, то Марат спит.", "Марат спит?"],
     "Марат спит."),
    (["Если Тимур поёт, то Марат спит.", "Если Тимур поёт, то Марат не спит.", "Тимур поёт?"],
     "Тимур не поёт."),
    # the barber: he may shave himself, or not, by either half; by both he can do neither
    (["Тимур бреет всех, кто не бреет себя.", "Тимур бреет себя?"], "Тимур бреет себя."),
    (["Тимур бреет всех тех и только тех, кто не бреет себя.", "Тимур бреет себя?"],
     "Это противоречит себе. Тимур бреет себя, если Тимур не бреет себя."),
    (["Тимур бреет всех тех и только тех, кто не бреет себя.", "Марат бреет себя.",
      "Тимур бреет Марата?"], "Тимур не бреет Марата."),
]


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("talk,answer", TALKS)
async def test_what_is_told_of_whoever_it_is(tmp_path, talk, answer):
    async with harness.OfflineChat(tmp_path / "whoever.sqlite3") as chat:
        for line in talk:
            said = await chat.say(line)
    assert said == answer
