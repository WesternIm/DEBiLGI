"""«Если», «или», «не»: premises drawn at random, and what follows counted out.

    python scripts/offline/propositions_bench.py [--seed 1] [--times 100] [--wrong 10]

Each problem has a few premises over three things that may be so («Захар спит», «Свет горит») and
asks of one of them. The right answer is not taken from a book of forms: every way the three may be
is laid out, and what is so in all of the ways the premises leave is so. So the well-known slips
(«Если дождь, то мокро. Мокро. Идёт дождь?») come by themselves, with nothing marking them.
"""

from __future__ import annotations

import argparse
import itertools
import random
from collections import Counter

WHO = ("Захар", "Марат", "Тимур", "Герман", "Руслан", "Прохор")
DOES = ("спит", "поёт", "молчит", "бежит", "курит", "рисует", "читает", "плавает")
YES, NO, UNKNOWN, UNREAD = "да", "нет", "не знаю", "не прочёл"


def _said(thing, so: bool) -> str:
    who, does = thing
    return f"{who} {'' if so else 'не '}{does}"


def problem(seed: int, at: int) -> tuple[list[str], str, str]:
    """(what is told, what is asked, the right answer)."""
    chance = random.Random(f"{seed}/{at}")
    while True:
        things = list(zip(chance.sample(WHO, 3), chance.sample(DOES, 3), strict=True))
        told, holds = [], []
        for _ in range(chance.choice((1, 2))):
            (one, p), (other, q) = ((i, chance.random() < 0.7) for i in chance.sample(range(3), 2))
            if chance.random() < 0.65:
                told.append(f"Если {_said(things[one], p)}, то {_said(things[other], q)}.")
                holds.append(lambda w, a=one, p=p, b=other, q=q: w[a] != p or w[b] == q)
            else:
                told.append(f"{_said(things[one], p)} или {_said(things[other], q)}.")
                holds.append(lambda w, a=one, p=p, b=other, q=q: w[a] == p or w[b] == q)
        spoken = sorted({i for i in range(3) if any(things[i][0] in line for line in told)})
        fact, so = chance.choice(spoken), chance.random() < 0.5
        told.append(_said(things[fact], so) + ".")
        holds.append(lambda w: w[fact] == so)
        asked = chance.choice([i for i in spoken if i != fact])
        worlds = [w for w in itertools.product((False, True), repeat=3)
                  if all(h(w) for h in holds)]
        if not worlds:
            continue  # (the premises go against each other)
        found = {w[asked] for w in worlds}
        return told, _said(things[asked], True) + "?", (
            UNKNOWN if len(found) > 1 else YES if found.pop() else NO)


def answer(told: list[str], asked: str) -> str:
    from debilgi.language.semantic_graph import moves_on_records, read_thoughts

    read = [read_thoughts(line, perspective="user") for line in told]
    question = read_thoughts(asked, perspective="user")
    if not all(read) or len(question) != 1:
        return UNREAD
    kind, thought = moves_on_records(question[0], tuple(t for r in read for t in r),
                                     single=frozenset())[0]
    if kind not in {"answer", "guess"} or any(
            d.role == "condition" and not d.argument.head.lemma.startswith("но ")
            for d in thought.dependencies):
        return UNKNOWN  # («Захар спит, если …»: that is not known by itself)
    return NO if thought.negated else YES


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("--seed", type=int, default=1)
    options.add_argument("--times", type=int, default=100)
    options.add_argument("--wrong", type=int, default=10)
    given = options.parse_args()
    table, wrong = Counter(), []
    for at in range(given.times):
        told, asked, right = problem(given.seed, at)
        got = answer(told, asked)
        table[right, got] += 1
        if got != right:
            wrong.append((*told, asked, right, got))
    for (right, got), times in sorted(table.items()):
        print(f"{right:>9} → {got:<10} {times}")
    print(f"верно {sum(n for (r, g), n in table.items() if r == g)} из {sum(table.values())}")
    for one in wrong[:given.wrong]:
        print("  ", *one, sep=" | ")


if __name__ == "__main__":
    main()
