"""Finds, in lists of words and numbers, the word whose number comes out of those before it, on one
half of the lists, and asks it of the other; then once more with the numbers shuffled.

    python scripts/offline/ledger_bench.py lists.json [--check]

``lists.json``: {"name": [["word", …], number or "1/2", sure], …}. The other half is only looked at
with --check: look at it once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from debilgi.reckoning.ledgers import Entry, find, tried


def _of_first(name: str) -> bool:
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2 == 0


def _said(found) -> str:
    return (f"{found.word}: {found.way}, {found.right} of {len(found.cases)} exactly, "
            f"{sum(c.chance < 0.05 for c in found.cases)} near, {found.lost} too broken, "
            f"by chance {found.by_chance:.2g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lists", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--shuffles", type=int, default=20)
    args = parser.parse_args()
    lists = {name: tuple(Entry(tuple(words), Fraction(number), sure)
                         for words, number, sure in entries)
             for name, entries in json.loads(args.lists.read_text(encoding="utf-8")).items()}
    first = [e for n, e in lists.items() if _of_first(n)]
    other = [e for n, e in lists.items() if not _of_first(n)]
    found = find(first)
    print(f"{len(first)} lists to find in, {len(other)} to check on")
    for one in found:
        print("  found", _said(one))
        if args.check:
            print("  on the others", _said(tried(other, one.word, one.way)))
    wrongly = 0
    for seed in range(args.shuffles):
        rng = random.Random(seed)
        numbers = [e.number for entries in first for e in entries]
        rng.shuffle(numbers)
        mixed = iter(numbers)
        wrongly += bool(find([tuple(replace(e, number=next(mixed)) for e in entries)
                              for entries in first]))
    print(f"with the numbers shuffled something was found {wrongly} times of {args.shuffles}")


if __name__ == "__main__":
    main()
