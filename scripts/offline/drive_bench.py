"""How the bot learns to drive a pointer. ``python scripts/offline/drive_bench.py [LIVES]``.

The nine measures of the plan, written before the code.  Every life starts from nothing: it is told
neither how far a push carries nor which way, how late, or whether it is the pointer that moves.
"""

from __future__ import annotations

import copy
import random
import sys
from concurrent.futures import ProcessPoolExecutor

from debilgi.games.drive import Drive, driven
from debilgi.play.hand import Driver, Hand

POP = {"kind": "pop"}
FLY = {"kind": "fly", "speed": 5.0}
OTHER = {
    "втрое слабее": {"gain": 0.33}, "втрое сильнее": {"gain": 3.0},
    "вверх ногами": {"upside": True}, "повёрнута на 30": {"turned": 30.0},
    "вид крутится": {"camera": True}, "рывок едет дальше": {"quicker": 1.0},
    "окно 1920×1080": {"window": (1920, 1080)}, "цель мельче": {"size": 30.0},
    "задержка 9": {"lag": 9},
}


def play(mind: Driver, trials: int, seed: int, **setting) -> list[dict]:
    """By tens of targets: hits, moments above the fewest possible, how far off the throws end."""
    game, dice, out = Drive(seed=seed, **setting), random.Random(seed), []
    mind.begin()
    for _ in range(0, trials, 10):
        threw, false = len(mind.log), game.false
        came = driven(mind, game, 10, dice)
        over = [took - least for good, right, took, least in came if right and took is not None]
        out.append({"hit": sum(right for _, right, *_ in came), "over": over,
                    "off": mind.log[threw:], "false": game.false - false})
    return out


def life(seed: int) -> dict[str, list[dict]]:
    mind = Driver(Hand(40.0))
    got = {"1 курсор, с нуля": play(mind, 100, seed, **POP)}
    for name, change in OTHER.items():
        got[f"с нуля: {name}"] = play(Driver(Hand(40.0)), 60, seed, **{**POP, **change})
        got[f"подменили: {name}"] = play(copy.deepcopy(mind), 60, seed + 1000, **{**POP, **change})
    got["8 летит, с нуля"] = play(Driver(Hand(40.0)), 100, seed, **FLY)
    return got


def mean(values) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 2) if values else None


def main() -> None:
    lives = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with ProcessPoolExecutor() as pool:
        many = list(pool.map(life, range(1, lives + 1)))
    print("по десяткам целей: попал | лишних мигов | промах броска в размерах цели | бросков")
    for name in many[0]:
        tens = list(zip(*(m[name] for m in many), strict=True))
        print(f"{name:32}", *(
            f"{mean(t['hit'] for t in ten)}|{mean(v for t in ten for v in t['over'])}|"
            f"{mean(v for t in ten for v in t['off'])}|{mean(len(t['off']) for t in ten)}"
            for ten in tens[:4]), "…", *(f"{mean(t['hit'] for t in ten)}" for ten in tens[4:]))


if __name__ == "__main__":
    main()
