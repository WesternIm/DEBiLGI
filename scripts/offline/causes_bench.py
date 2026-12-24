"""Causes told from coincidences (``play/causes.py``).

Run: PYTHONPATH=src python scripts/offline/causes_bench.py [--worlds 60] [--goes 400] [--seed 1]
Made-up worlds of five things, where some bring others about, not every time, and some two are
brought about by one third. Compared over the same number of goes: the bot that chooses what to do;
one that does things at random; one that only watches, and holds for a cause whatever comes along
with a later thing. Printed: how many causes each named, how many of them are none, and how many of
the real ones it found. Then each is asked to get a thing without touching it, for every thing that
something brings: how often it came, against how often it comes by the best of the deeds.
"""

from __future__ import annotations

import argparse
import random

from debilgi.games.room import Room
from debilgi.play.causes import Causes, _surer

THINGS = 5


def main(worlds: int, goes: int, seed: int) -> None:
    made, score, used, got = random.Random(seed), {}, 0, {}

    def count(name: str, named: set, real: set) -> None:
        have = score.setdefault(name, [0, 0, 0, 0])
        for n, more in enumerate((len(named), len(named - real), len(named & real), len(real))):
            have[n] += more

    for _ in range(worlds):
        world, luck = Room(made, THINGS), random.Random(made.random())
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
        for thing in {b for _, b in world.by}:
            def often(deed, luck=luck, world=world, thing=thing):
                return sum(thing in world.go((deed, None), luck) for _ in range(200)) / 200
            along = [a for a, b in watches if b == thing]
            picks = {"chooses": chooses.to_get(thing), "anyhow": anyhow.to_get(thing),
                     "watches": max(along, default=None, key=lambda a: sum(
                         thing in g for g in seen if a in g) / max(1, sum(a in g for g in seen)))}
            got.setdefault("the best", []).append(max(
                often(a) for a in range(THINGS) if a != thing))
            for name, pick in picks.items():
                got.setdefault(name, []).append(often(pick))
        count("chooses", chooses.brings(), world.brings())
        count("anyhow", anyhow.brings(), world.brings())
        count("watches", watches, world.brings())
        count("straight", chooses.straight(), set(world.by))
        count("all as straight", chooses.brings(), set(world.by))
    print(f"goes used by the choosing one: {used / worlds:.0f} of {goes}")
    for name, (named, wrong, right, real) in score.items():
        print(f"{name}: named {named}, of them no cause {wrong} ({wrong / max(1, named):.0%}); "
              f"found {right} of {real} ({right / max(1, real):.0%})")
    print("asked to get a thing, it came: " + ", ".join(
        f"{name} {sum(all_of) / len(all_of):.0%}" for name, all_of in got.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=60)
    parser.add_argument("--goes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    given = parser.parse_args()
    main(given.worlds, given.goes, given.seed)
