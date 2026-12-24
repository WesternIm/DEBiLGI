"""All 256 forms of the syllogism, with words of every day or with words made up anew.

    python scripts/offline/syllogism_bench.py [--seed 1] [--made-up] [--wrong 10]

What follows in each form is not taken from a book: every way three sorts of things may overlap is
laid out, and what is so in all of them follows, what is so in none goes against it, and the rest
is not known. Whoever says «Все коты звери» is taken to mean that there are cats. The words are
drawn anew by the seed, so there is nothing to learn by heart.
"""

from __future__ import annotations

import argparse
import itertools
import random
from collections import Counter
from functools import cache

import logic_bench

FORMS = {"A": "Все {0} {1}", "E": "Ни один {2} не {3}", "I": "Некоторые {0} {1}",
         "O": "Некоторые {0} не {1}"}
USUAL = ("кот", "волк", "лис", "слон", "повар", "сосед", "врач", "студент", "сын", "тигр")
YES, NO, UNKNOWN, UNREAD = "да", "нет", "не знаю", "не прочёл"
_KINDS = tuple(itertools.product((False, True), repeat=3))[1:]


def _holds(form: str, there, one: int, other: int) -> bool:
    ones = [sort for sort in there if sort[one]]
    return {"A": all(s[other] for s in ones), "E": not any(s[other] for s in ones),
            "I": any(s[other] for s in ones), "O": not all(s[other] for s in ones)}[form]


@cache
def _worlds() -> tuple:
    """Every way things of three sorts may be there, with some of each sort."""
    return tuple(there for n in range(1, len(_KINDS) + 1)
                 for there in itertools.combinations(_KINDS, n)
                 if all(any(sort[i] for sort in there) for i in range(3)))


def follows(major: str, minor: str, figure: int, asked: str) -> str:
    """Of S (0), M (1) and P (2)."""
    first = (1, 2) if figure in (1, 3) else (2, 1)
    second = (0, 1) if figure in (1, 2) else (1, 0)
    said = {_holds(asked, w, 0, 2) for w in _worlds()
            if _holds(major, w, *first) and _holds(minor, w, *second)}
    return UNKNOWN if len(said) != 1 else YES if said.pop() else NO


def forms():
    return itertools.product("AEIO", "AEIO", (1, 2, 3, 4), "AEIO")


def _words(chance: random.Random, made_up: bool) -> list[str]:
    if not made_up:
        return chance.sample(USUAL, 3)
    return [logic_bench._made_up(chance, end) for end in ("к", "н", "р")]


def _say(form: str, one: str, other: str) -> str:
    many = (logic_bench.forms(w)["мн"] for w in (one, other))
    return FORMS[form].format(*many, one, other)


def case(seed: int, at: int, form, made_up: bool = False) -> tuple[list[str], str, str]:
    """(what is told, what is asked, the right answer)."""
    major, minor, figure, asked = form
    s, m, p = _words(random.Random(f"{seed}/{at}"), made_up)
    first, second = (m, p) if figure in (1, 3) else (p, m), (s, m) if figure in (1, 2) else (m, s)
    return ([_say(major, *first) + ".", _say(minor, *second) + "."], _say(asked, s, p) + "?",
            follows(*form))


def answer(told: list[str], asked: str) -> str:
    """What the mind makes of it: no memory and no mouth in between."""
    from debilgi.language.own_talk import knowing
    from debilgi.language.semantic_graph import moves_on_records, read_thoughts

    with knowing(told):
        facts = tuple(t for line in told for t in read_thoughts(line, perspective="user"))
        question = read_thoughts(asked, perspective="user")
    if len(facts) != len(told) or len(question) != 1:
        return UNREAD
    kind, thought = moves_on_records(question[0], facts, single=frozenset())[0]
    if kind not in {"answer", "guess"}:
        return UNKNOWN
    return YES if _claims(thought) == _claims(question[0]) else NO


def _claims(thought) -> tuple:
    return thought.negated, [m.lemma for d in thought.dependencies if d.role == "subject"
                             for m in d.argument.modifiers]


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("--seed", type=int, default=1)
    options.add_argument("--made-up", action="store_true")
    options.add_argument("--wrong", type=int, default=10)
    given = options.parse_args()
    table, wrong = Counter(), []
    for at, form in enumerate(forms()):
        told, asked, right = case(given.seed, at, form, given.made_up)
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
