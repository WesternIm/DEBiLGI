"""How the bot learns to carry. ``python scripts/offline/carry_bench.py [LIVES]``.

The measures of the plan, written before the code.  A life begins with a hand that can drive and
knows nothing of taking, letting go or where things belong.
"""

from __future__ import annotations

import random
import sys
from concurrent.futures import ProcessPoolExecutor

from debilgi.games.carry import BLUE, HOLE, NEST, RED, Carry, carried
from debilgi.games.drive import Drive, driven
from debilgi.play.chain import Chain
from debilgi.play.hand import Driver, Hand

TWO = {"pairs": ((RED, HOLE), (BLUE, NEST))}
SWAPPED = {"pairs": ((RED, NEST), (BLUE, HOLE))}


def begun(seed: int, **mouse) -> Driver:
    mind = Driver(Hand(40.0))
    mind.begin()
    driven(mind, Drive(seed=seed, kind="pop", **mouse), 60, random.Random(seed))
    return Driver(mind.hand, Chain(mind.reflex.lead, mind.reflex.body),
                  miss=mind.miss, usual=mind.usual)


def play(mind: Driver, tens: int, seed: int, **game) -> list[tuple[int, float]]:
    """By tens: how many were brought where they belong, and the moments one took."""
    ground, dice, out = Carry(seed=seed, **game), random.Random(seed), []
    mind.begin()
    for _ in range(tens):
        before = len(ground.log)
        out.append((sum(carried(mind, ground, 10, dice)), sum(ground.log[before:]) / 10))
    return out


def life(seed: int) -> dict[str, list[tuple[int, float]]]:
    mind = begun(seed)
    got = {"1 вещь, место, камень": play(begun(seed), 5, seed),
           "2 две вещи, два места": play(mind, 5, seed, **TWO),
           "4 места поменялись": play(mind, 5, seed + 9, **SWAPPED),
           "3 щелчком, одна вещь": play(begun(seed), 5, seed, click=True),
           "3 щелчком, две вещи": play(begun(seed), 5, seed, click=True, **TWO),
           "5 выскальзывает": play(begun(seed), 5, seed, slip=0.02)}
    for name, mouse in {"окно 1920×1080": {"window": (1920, 1080)}, "мышка слабее": {"gain": 0.33},
                        "задержка 9": {"lag": 9}}.items():
        got[f"6 {name}"] = play(begun(seed, **mouse), 5, seed, **TWO, **mouse)
    return got


def main() -> None:
    lives = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with ProcessPoolExecutor() as pool:
        many = list(pool.map(life, range(1, lives + 1)))
    print("по десяткам: принёс куда надо | мигов на одну; худшая жизнь в последнем десятке")
    for name in many[0]:
        tens = zip(*(one[name] for one in many), strict=True)
        said = [f"{sum(r for r, _ in ten) / lives:.1f}|{sum(t for _, t in ten) / lives:.0f}"
                for ten in tens]
        print(f"{name:24}", *said, "|", min(one[name][-1][0] for one in many))


if __name__ == "__main__":
    main()
