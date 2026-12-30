"""«хлеб или молоко»: which of the two is not known, and formulas the reading of words gives up."""

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import apply_thought_profile

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def all_thoughts(monkeypatch):
    import os

    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    kept = dict(os.environ)
    apply_thought_profile()
    yield
    os.environ.clear()
    os.environ.update(kept)


def _chat(path):
    spec = importlib.util.spec_from_file_location("h", ROOT / "scripts/offline/seed_harness.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    return harness.OfflineChat(path / "x.sqlite3")


async def test_neither_of_two_is_told_as_a_fact(all_thoughts, tmp_path):
    async with _chat(tmp_path) as chat:
        await chat.say("Вася купил хлеб или молоко.")
        said = str(await chat.say("Что купил Вася?"))
        assert "хлеб" in said and "или" in said and "молоко" in said
        await chat.say("Захар в зале или в подвале.")
        assert "или" in str(await chat.say("Где Захар?"))
        await chat.say("Захара нет в зале.")
        assert "Захар в подвале." in str(await chat.say("Где Захар?"))


async def test_what_is_said_of_a_thing_is_said_once(all_thoughts, tmp_path):
    async with _chat(tmp_path) as chat:
        await chat.say("Гипотеза систематических ошибок предполагает неточность калибровки "
                       "цефеид или пылевое поглощение.")
        said = str(await chat.say("Что предполагает гипотеза систематических ошибок?"))
        assert said.count("систематических ошибок") == 1
        assert "неточность калибровки цефеид" in said and "пылевое поглощение" in said


@pytest.mark.parametrize(("asked", "answer"), [
    ("Чему равна f'(0), если f(z) = √(0,3*(1+z)^3 + 0,7)?", "9/20"),
    ("∫ от 0 до 1 1/√(0,3*(1+x)^3 + 0,7) dx = ?", "0,77143"),
    ("(73,04 - 67,4) / √(1,04^2 + 0,5^2) = ?", "4,8876"),
    ("Найдите производную t^(2/3)", "2/(3*t^(1/3))"),
    ("Сколько метров в 3 мегапарсеках?", "92570327444742000000000 метров"),
])
async def test_a_formula_is_reckoned_in_the_talk(all_thoughts, tmp_path, asked, answer):
    async with _chat(tmp_path) as chat:
        assert answer in str(await chat.say(asked))
