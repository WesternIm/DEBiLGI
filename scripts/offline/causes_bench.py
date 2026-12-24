"""Causes told from coincidences (``play/causes.py``).

Run: PYTHONPATH=src python scripts/offline/causes_bench.py [--worlds 60] [--goes 400] [--seed 1]
Made-up worlds of five things, where some bring others about, not every time, and some two are
brought about by one third. Compared over the same number of goes: the bot that chooses what to do;
one that does things at random; one that only watches, and holds for a cause whatever comes along
with a later thing. Printed: how many causes each named, how many of them are none, and how many of
the real ones it found.
"""

from __future__ import annotations

import argparse
import random

from debilgi.play.causes import Causes, _surer

THINGS = 5


class World:
    """Things in an order nobody tells; each may be brought about by those before it."""

    def __init__(self, luck: random.Random) -> None:
        self.order = luck.sample(range(THINGS), THINGS)
        self.alone = [luck.uniform(0.05, 0.3) for _ in range(THINGS)]
        self.by = {(a, b): luck.uniform(0.7, 0.95) for n, b in enumerate(self.order)
                   for a in self.order[:n] if luck.random() < 0.35}

    def go(self, deed, luck: random.Random) -> list[int]:
        came: list[int] = []
        for thing in self.order:
            if thing == deed[1]:
                continue
            if thing == deed[0] or luck.random() < self.alone[thing] or any(
                    (a, thing) in self.by and luck.random() < self.by[a, thing] for a in came):
                came.append(thing)
        return came

    def brings(self) -> set[tuple[int, int]]:
        found = set(self.by)
        while more := {(a, d) for a, b in found for c, d in found if b == c} - found:
            found |= more
        return found


def main(worlds: int, goes: int, seed: int) -> None:
    made, score, used = random.Random(seed), {}, 0

    def count(name: str, named: set, real: set) -> None:
        have = score.setdefault(name, [0, 0, 0, 0])
        for n, more in enumerate((len(named), len(named - real), len(named & real), len(real))):
            have[n] += more

    for _ in range(worlds):
        world, luck = World(made), random.Random(made.random())
        chooses, anyhow = Causes(THINGS), Causes(THINGS)
        for _go in range(goes):
            deed = chooses.wish(luck)
            if deed is None:
                break
            chooses.saw(deed, world.go(deed, luck))
            used += 1
            deed = luck.choice([(None, None), *((a, None) for a in range(THINGS))])
            anyhow.saw(deed, world.go(deed, luck))
        seen = [world.go((None, None), luck) for _ in range(goes)]
        watches = set()
        for a in range(THINGS):
            for b in range(THINGS):
                if a == b or sum(a in g and b in g and g.index(a) < g.index(b) for g in seen) < sum(
                        a in g and b in g for g in seen) / 2:
                    continue
                with_a = [b in g for g in seen if a in g]
                without = [b in g for g in seen if a not in g]
                if _surer(sum(with_a), len(with_a), sum(without), len(without)) >= (
                        chooses._enough):
                    watches.add((a, b))
        count("chooses", chooses.brings(), world.brings())
        count("anyhow", anyhow.brings(), world.brings())
        count("watches", watches, world.brings())
        count("straight", chooses.straight(), set(world.by))
        count("all as straight", chooses.brings(), set(world.by))
    print(f"goes used by the choosing one: {used / worlds:.0f} of {goes}")
    for name, (named, wrong, right, real) in score.items():
        print(f"{name}: named {named}, of them no cause {wrong} ({wrong / max(1, named):.0%}); "
              f"found {right} of {real} ({right / max(1, real):.0%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=60)
    parser.add_argument("--goes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    given = parser.parse_args()
    main(given.worlds, given.goes, given.seed)
