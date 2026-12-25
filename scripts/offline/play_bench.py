"""How well the bot follows hidden things, and whether the mind behind it is a general one.

Each life starts from nothing and learns by its own tries (``school``, then ``life``: any number of
cups, any pace); then it is tried on rounds it never saw.  Nothing is learned during those tries
unless the line says so.  Chance is one over the number of cups.

    PYTHONPATH=src python scripts/offline/play_bench.py [--lives 4] [--save skill.json]
"""

from __future__ import annotations

import argparse
import copy
import math
import random
from collections import Counter
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

from debilgi.games.follow import Round
from debilgi.play.player import Player

STEPS = (dict(swaps=1, cups=2, pace=30), dict(pace=20), dict(pace=14), dict(pace=10),
         dict(path="line"))
UNSEEN = {
    "накрыли и не двигают": dict(swaps=0),
    "два медленно": dict(cups=2, pace=30),
    "три, быстро, сквозь друг друга": dict(pace=7, swaps=10, path="line"),
    "пять, быстро": dict(cups=5, swaps=10, pace=8),
    "семь": dict(cups=7, swaps=10, pace=8),
    "по кругу втроём": dict(cups=4, path="ring", swaps=6, pace=10),
    "широкое окно": dict(window=(1920, 700), pace=9),
    "маленькое окно": dict(window=(320, 240), pace=9),
    "сильная дрожь": dict(shake=4, pace=9),
    "шарик на глазах переложили": dict(rehide=True, swaps=6),
    "пять, слишком быстро, сквозь": dict(cups=5, swaps=8, pace=4, path="line"),
    "накрыли тканью и перемешали, 3": dict(cloth=True),
}


class Ruled(Round):
    """Rules made up after the mind was finished: the plus is for the cup that stands so, wherever
    the ball is.  A round where two cups could be meant is not played."""

    def __init__(self, rule: str, **rules) -> None:
        super().__init__(**rules)
        self.rule = rule
        self.frames = list(super().show())
        cups = self.cups_now
        way = [sum(math.dist(b[0][i], a[0][i]) for a, b in pairwise(self.truth[15:]))
               for i in range(self.cups)]
        order = sorted(way)
        self.clear = min(order[-1] - order[-2], order[1] - order[0]) > 0.15 * order[-1]
        self.target = {"left": min(cups), "least": cups[way.index(order[0])],
                       "most": cups[way.index(order[-1])]}[rule]
        self.held = cups[self.ball]

    def show(self):
        return iter(self.frames)

    def answer(self, x: float, y: float) -> tuple:
        plus, _ = super().answer(x, y)
        opened = [(a, b - self.size * 1.6) for a, b in self.cups_now]
        return plus, tuple(self._frame(opened, self.held) for _ in range(3))


def play(player: Player, seed: int, dice: random.Random | None = None, rule: str = "",
         **rules) -> tuple:
    game = Ruled(rule, seed=seed, **rules) if rule else Round(seed=seed, **rules)
    if rule and not game.clear:
        return play(player, seed + 500_000_000, dice, rule, **rules)
    player.begin()
    for frame in game.show():
        player.watch(frame)
    choice = player.choose(dice)
    plus, opened = game.answer(choice.x, choice.y)
    return plus, choice, player.learn(plus, opened)


def school(player: Player, seed: int, count: int = 60, **rules) -> list[tuple]:
    dice = random.Random(seed)
    return [play(player, seed * 100_000 + i, dice, **STEPS[i * len(STEPS) // count], **rules)
            for i in range(count)]


def wild(seed: int) -> dict:
    dice = random.Random(seed)
    return dict(cups=dice.randint(2, 6), swaps=dice.randint(2, 9), pace=dice.randint(3, 14),
                path=dice.choice(("arc", "line", "line", "ring")), shake=dice.choice((0.5, 1, 2)))


def life(player: Player, seed: int, count: int = 100, start: int = 0) -> list[tuple]:
    dice = random.Random(seed)
    return [play(player, seed * 70_001 + i, dice, **wild(seed * 1000 + i))
            for i in range(start, start + count)]


def tried(player: Player, seed: int, count: int, **rules) -> list[tuple]:
    player = copy.deepcopy(player)
    player.learning = False
    return [play(player, 9_000_000 + seed * 1000 + i, None, **rules) for i in range(count)]


def grown(seed: int, foresight: bool = True) -> Player:
    player = Player()
    player.motion.foresight = foresight
    school(player, seed)
    life(player, seed)
    return player


def _right(rounds: list[tuple]) -> float:
    return sum(r[0] for r in rounds) / len(rounds)


def _job(job: tuple) -> tuple:
    what, seed = job
    if what == "learn":  # three games from nothing, the same mind
        curves = {kind: [r[0] for r in school(Player(), seed, kind=kind)]
                  for kind in ("cups", "pit", "blink")}
        return what, curves
    if what == "ruled":
        curves = {}
        for rule in ("left", "least", "most"):
            player, dice = Player(), random.Random(seed)
            curves[rule] = [play(player, seed * 91_000 + i, dice, rule, cups=4, pace=9, swaps=6)[0]
                            for i in range(50)]
        return what, curves
    if what == "practice":
        player, rows = Player(), []
        school(player, seed)
        for stage in range(4):
            if stage:
                life(player, seed, 60, stage * 60)
            still = copy.deepcopy(player)
            still.learning = False
            rounds = [play(still, 8_000_000 + seed * 1000 + i, None, **wild(8_000 + seed * 100 + i))
                      for i in range(30)]
            rows.append([(r[1].sure, r[0]) for r in rounds])
        return what, rows
    if what in ("unseen", "blind"):
        player = grown(seed, foresight=what == "unseen")
        return what, {name: [(r[1].sure, r[0]) for r in tried(player, seed, 25, **rules)]
                      for name, rules in UNSEEN.items()}
    if what == "cloth":  # it can't be followed at all: does living with it teach that?
        player, dice = grown(seed), random.Random(seed)
        rounds = [play(player, seed * 43 + i, dice, cloth=True) for i in range(60)]
        return what, [(r[1].sure, r[0]) for r in rounds]
    if what == "turned":  # the skill of one game carried into its opposite, and back
        player = grown(seed)
        dice = random.Random(seed)
        there = [play(player, seed * 31 + i, dice, kind="pit")[0] for i in range(40)]
        back = [play(player, seed * 37 + i, dice)[0] for i in range(40)]
        return what, (there, back)
    player = grown(seed)  # "stolen": every third time the ball is quietly taken away
    rows = []
    for i in range(60):
        rules = wild(seed * 555 + i)
        rows.append((i % 3 == 2, *play(player, seed * 41 + i, None, stolen=i % 3 == 2, **rules)))
    after = _right(tried(player, seed, 40, pace=9))
    return what, ([(s, plus, choice.sure, lesson.kind, lesson.bits)
                   for s, plus, choice, lesson in rows], after)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lives", type=int, default=3)
    parser.add_argument("--save", type=Path)
    given = parser.parse_args()
    parts = ("unseen", "blind", "practice", "stolen", "learn", "turned", "cloth", "ruled")
    jobs = [(what, seed) for what in parts
            for seed in range(1, given.lives + 1)]
    with Pool() as pool:
        done = pool.map(_job, jobs, chunksize=1)
    by = {what: [r for w, r in done if w == what] for what, _ in jobs}

    print("С нуля, верных по десяткам попыток")
    for kind in ("cups", "pit", "blink"):
        runs = [c[kind] for c in by["learn"]]
        print(f"  {kind:6}", [round(sum(sum(r[i:i + 10]) for r in runs) / len(runs), 1)
                              for i in range(0, 60, 10)])
    print("Правила, придуманные после ума, из 4 стаканов")
    for rule in ("left", "least", "most"):
        runs = [c[rule] for c in by["ruled"]]
        print(f"  {rule:6}", [round(sum(sum(r[i:i + 10]) for r in runs) / len(runs), 1)
                              for i in range(0, 50, 10)])
    print("Новые условия: верно / уверен; без предсказания движения")
    for name in UNSEEN:
        rows = [x for r in by["unseen"] for x in r[name]]
        blind = [x for r in by["blind"] for x in r[name]]
        print(f"  {name:34} {sum(p for _, p in rows) / len(rows):.2f} / "
              f"{sum(s for s, _ in rows) / len(rows):.2f}; "
              f"{sum(p for _, p in blind) / len(blind):.2f}")
    print("Опыт: после школы, 60, 120, 180 игр")
    print("  верно ", [round(sum(p for r in by["practice"] for _, p in r[i])
                             / sum(len(r[i]) for r in by["practice"]), 3) for i in range(4)])
    last = [x for r in by["practice"] for x in r[3]]
    for low, high in ((0, 0.6), (0.6, 0.85), (0.85, 1.01)):
        some = [x for x in last if low <= x[0] < high]
        if some:
            print(f"  уверен {low}–{min(high, 1)}: игр {len(some)}, думал "
                  f"{sum(s for s, _ in some) / len(some):.2f}, вышло "
                  f"{sum(p for _, p in some) / len(some):.2f}")
    print("Игра наоборот после напёрстков, верных по десяткам, и обратно")
    for part in (0, 1):
        print("  ", [round(sum(sum(r[part][i:i + 10]) for r in by["turned"]) / len(by["turned"]), 1)
                     for i in range(0, 40, 10)])
    print("Ткань, 60 игр подряд: уверен / верно в первые и последние 20")
    for span in (slice(0, 20), slice(40, 60)):
        some = [x for r in by["cloth"] for x in r[span]]
        print(f"   {sum(s for s, _ in some) / len(some):.2f} / "
              f"{sum(p for _, p in some) / len(some):.2f}")
    rows = [x for r in by["stolen"] for x in r[0]]
    taken, fair = [x for x in rows if x[0]], [x for x in rows if not x[0]]
    print("Шарик убирали каждый третий раз")
    print("  когда убрали, сказал:", dict(Counter(x[3] for x in taken)),
          "первый раз удивился на", round(sum(r[0][2][4] for r in by["stolen"])
                                          / len(by["stolen"]), 1), "бит")
    print("  когда не трогали:", dict(Counter(x[3] for x in fair)))
    early, late = ([r[0][i][2] for r in by["stolen"] for i in span]
                   for span in (range(2), range(50, 60)))
    print(f"  уверенность в начале {sum(early) / len(early):.2f}, в конце "
          f"{sum(late) / len(late):.2f}; навык после: "
          f"{sum(r[1] for r in by['stolen']) / len(by['stolen']):.2f}")
    if given.save:
        player = grown(1)
        life(player, 2, 200)
        player.save(given.save)


if __name__ == "__main__":
    main()
