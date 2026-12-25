"""All, some and none: what follows in every form of the syllogism, and in talk."""

import importlib.util
import sys
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "offline"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    made = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, made)
    spec.loader.exec_module(made)
    return made


_script("logic_bench")
bench = _script("syllogism_bench")
harness = _script("seed_harness")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_what_follows_is_known_by_the_forms_themselves():
    right = {form: bench.follows(*form) for form in bench.forms()}
    assert right["A", "A", 1, "A"] == bench.YES       # Barbara
    assert right["E", "A", 1, "E"] == bench.YES       # Celarent
    assert right["A", "A", 2, "A"] == bench.UNKNOWN   # the middle one is not shared out
    assert right["A", "A", 3, "I"] == bench.YES       # Darapti: there are such
    assert right["A", "A", 1, "O"] == bench.NO
    assert sorted(map(list(right.values()).count, (bench.YES, bench.NO))) == [24, 24]


@pytest.mark.parametrize("part", range(4))
def test_every_form(part):
    wrong = []
    for at, form in enumerate(bench.forms()):
        if at % 4 == part:
            told, asked, right = bench.case(11, at, form)
            if (got := bench.answer(told, asked)) != right:
                wrong.append((*told, asked, right, got))
    assert not wrong


def test_nothing_wrong_is_said_of_words_made_up():
    wrong = []
    for at, form in enumerate(bench.forms()):
        if at % 5 == 0:
            told, asked, right = bench.case(12, at, form, made_up=True)
            got = bench.answer(told, asked)
            if got in {bench.YES, bench.NO} and got != right:
                wrong.append((*told, asked, right, got))
    assert not wrong


@pytest.mark.parametrize("talk,answer", [
    (["Не все рыбы плавают.", "Все рыбы плавают?"], "Некоторые рыбы не плавают."),
    (["Только повара ходят в столовую.", "Захар ходит в столовую.", "Захар повар?"],
     "Захар повар."),
    (["Все вороны чёрные.", "Клара не чёрная.", "Клара ворона?"], "Клара не ворона."),
    (["Некоторые врачи рыбаки.", "Все рыбаки терпеливы.", "Некоторые врачи терпеливы?"],
     "Некоторые врачи терпеливы."),
    (["Все врачи умные.", "Ни один повар не умный.", "Ни один повар не врач?"],
     "Ни один повар не врач."),
    # what may be so and may not
    (["Все волки звери.", "Марат зверь.", "Марат волк?"], "Я не знаю, волк ли Марат."),
    (["Марат кот.", "Марат рыжий?"], "Я не знаю, рыжий ли Марат."),
    (["Все волки звери.", "Все звери волки?"],
     "Я не знаю, волки ли все звери."),
    # of the same sort of words, one shuts the other out
    (["Кеша попугай.", "Кеша воробей?"], "Кеша попугай."),
])
async def test_in_talk(tmp_path, talk, answer):
    async with harness.OfflineChat(tmp_path / "sets.sqlite3") as chat:
        for line in talk:
            said = await chat.say(line)
    assert said == answer
