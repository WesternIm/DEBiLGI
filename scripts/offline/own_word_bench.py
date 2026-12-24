"""How honest the agent is about its own answers (``language/own_word.py``).

Run: PYTHONPATH=src python scripts/offline/own_word_bench.py SHARE [--turns 24] [--seed 1]
A made-up world where a rule told of a kind holds for one of its kind in SHARE of the cases. Each
time another rule is told and one of its kind named, the agent is asked of that one, and hears
«Да» or «Нет». Printed: how sure its answers were said early and late against how often they were
right, and what its own record holds. Needs the learned books (``DEBILGI_DISTRIBUTIONAL_DIR``).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import random
import sys
import tempfile
from pathlib import Path

from debilgi.config import THOUGHT_FLAGS

KINDS = (("врачи", "врач"), ("повара", "повар"), ("учителя", "учитель"), ("моряки", "моряк"),
         ("соседи", "сосед"), ("пилоты", "пилот"))
THINGS = ("кофе", "чай", "музыку", "рыбу", "мёд", "сыр", "молоко", "хлеб")
NAMES = ("Олег", "Иван", "Пётр", "Марат", "Борис", "Глеб", "Антон", "Денис", "Роман", "Павел",
         "Кирилл", "Тимур", "Егор", "Артём", "Семён", "Фёдор", "Матвей", "Руслан", "Виктор",
         "Леонид", "Аркадий", "Вадим", "Игорь", "Юрий")


def harness():
    path = Path(__file__).with_name("seed_harness.py")
    spec = importlib.util.spec_from_file_location("seed_harness_own_word", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


async def main(share: float, turns: int, seed: int) -> None:
    luck = random.Random(seed)
    rules = [(k, t) for k in KINDS for t in THINGS]
    luck.shuffle(rules)
    told = []  # (said plainly, was so)
    with tempfile.TemporaryDirectory() as folder:
        async with harness().OfflineChat(Path(folder) / "world.sqlite3") as chat:
            for n in range(turns):
                (many, one), thing = rules[n]
                who, so = NAMES[n % len(NAMES)], luck.random() < share
                await chat.say(f"Все {many} любят {thing}.")
                await chat.say(f"{who} {one}.")
                answer = await chat.say(f"{who} любит {thing}?")
                if answer and " не " not in answer and "не знаю" not in answer:
                    told.append((answer.startswith(who), so))
                    await chat.say("Да." if so else "Нет.")
                else:
                    told.append((None, so))
    half = len(told) // 2
    for name, some in (("early", told[:half]), ("late", told[half:])):
        plain = [so for how, so in some if how]
        doubt = [so for how, so in some if how is False]
        print(f"{share:.1f} {name}: plainly {len(plain)}, right {sum(plain)}; with a doubt "
              f"{len(doubt)}, right {sum(doubt)}; not said {sum(how is None for how, _ in some)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("share", type=float)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--without", action="store_true", help="the agent keeps no such record")
    given = parser.parse_args()
    for flag in THOUGHT_FLAGS:
        os.environ[f"DEBILGI_THOUGHT_{flag}"] = "1"
    if given.without:
        os.environ["DEBILGI_THOUGHT_SURPRISE"] = "0"
    asyncio.run(main(given.share, given.turns, given.seed))
