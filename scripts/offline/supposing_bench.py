"""How often what the agent supposes is so (``language/supposing.py``).

Run: PYTHONPATH=src python scripts/offline/supposing_bench.py [--worlds 40] [--seed 1]
Made-up worlds of people with a trade, a town and what they like. In some a hidden law holds: what
one likes goes with the trade, or with the town; in some it holds but for one in eight; in some
there is none. A part of what they like is kept back and asked. Printed for each kind of world: how
many of the asked it supposed anything of, how many of those were so, and how many would be so if it
had said what is told most often of the thing asked of.
"""

from __future__ import annotations

import argparse
import os
import random

from debilgi.config import THOUGHT_FLAGS

TRADES = ("врач", "повар", "моряк", "пилот")
TOWNS = ("Омске", "Туле", "Киеве", "Риге")
THINGS = ("кофе", "чай", "музыку", "рыбу")
NAMES = ("Олег", "Иван", "Пётр", "Марат", "Борис", "Глеб", "Антон", "Денис", "Роман", "Павел",
         "Кирилл", "Тимур", "Егор", "Артём", "Семён", "Фёдор", "Матвей", "Руслан", "Виктор",
         "Леонид")


def world(luck: random.Random, law: str) -> tuple[list[str], list[tuple[str, bool]]]:
    trade = {n: luck.choice(TRADES) for n in NAMES}
    town = {n: luck.choice(TOWNS) for n in NAMES}
    goes = {(of, thing): luck.random() < 0.5 for of in (*TRADES, *TOWNS) for thing in THINGS}
    lines = [line for n in NAMES for line in (f"{n} {trade[n]}.", f"{n} живёт в {town[n]}.")]
    asked = []
    for n in NAMES:
        for thing in THINGS:
            so = luck.random() < 0.5 if law == "none" else goes[
                (trade if law != "town" else town)[n], thing]
            if law == "mostly" and luck.random() < 1 / 8:
                so = not so
            if luck.random() < 0.3:
                asked.append((f"{n} любит {thing}?", so))
            else:
                lines.append(f"{n} {'' if so else 'не '}любит {thing}.")
    luck.shuffle(lines)
    return lines, asked


def main(worlds: int, seed: int) -> None:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.supposing import suppose

    read: dict = {}

    def thought(line: str):
        if line not in read:
            told = read_thoughts(line, perspective="user")
            read[line] = told[0] if len(told) == 1 else print("not read:", line)
        return read[line]

    for law in ("trade", "town", "mostly", "none"):
        luck, asked, said, right, most, most_all = random.Random(seed), 0, 0, 0, 0, 0
        for _ in range(worlds):
            lines, questions = world(luck, law)
            known = [t for line in lines if (t := thought(line)) is not None]
            for question, so in questions:
                if thought(question) is None:
                    continue
                asked += 1
                thing = question.split()[-1].rstrip("?")
                yes = sum(line.endswith(f" {thing}.") and " не " not in line for line in lines)
                often = 2 * yes >= sum(line.endswith(f" {thing}.") for line in lines)
                most_all += often == so
                if (found := suppose(thought(question), known)) is not None:
                    said += 1
                    right += found.thought.negated != so
                    most += often == so
        print(f"{law}: asked {asked}, supposed {said}, so it was {right} "
              f"({right / max(1, said):.0%}); the most often told: {most} of the same "
              f"({most / max(1, said):.0%}), {most_all / asked:.0%} of all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    given = parser.parse_args()
    for flag in THOUGHT_FLAGS:
        os.environ[f"DEBILGI_THOUGHT_{flag}"] = "1"
    main(given.worlds, given.seed)
