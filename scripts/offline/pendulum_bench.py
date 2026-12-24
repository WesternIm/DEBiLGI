"""How the mind plays where all choose at once (measures written before the code).

    python scripts/offline/pendulum_bench.py [games]

Prints how far its choices are from what none can take advantage of in games small enough to know
that, and how it does in Pendulum against others; every pairing runs in a process of its own.
"""

from __future__ import annotations

import copy
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from debilgi.games.pendulum import Pendulum
from debilgi.play.blind import BlindMind
from debilgi.play.reads import Reads

LOOKS = 200
WATCHED = 20


class Grid:
    """Both choose at once; what the first gets is written down, the second gets the rest."""

    players = 2

    def __init__(self, *rows: tuple[float, ...]) -> None:
        self.rows = rows

    def start(self, dice):
        return "both"

    def choosers(self, state):
        return (0, 1) if state == "both" else ()

    def moves(self, state, who):
        return range(len(self.rows if who == 0 else self.rows[0]))

    def after(self, state, chosen, dice):
        return chosen[0], chosen[1]

    def end(self, state):
        if state == "both":
            return None
        got = self.rows[state[0]][state[1]]
        return got, 1 - got

    def seen(self, state, who):
        return state

    def guess(self, seen, dice):
        return seen


def anyhow(game, state, who, dice):
    return dice.choice(game.moves(state, who))


def table_bot(game, state, who, dice):
    """The simple player that the game itself comes with."""
    if state.laid:
        return dice.randint(1, len(state.hands[who]) + 1) == 1
    return min(state.hands[who], key=lambda card: (
        (14 - card, abs(8 - card), card - 2)[state.phase] + dice.random() * 10))


def highest(game, state, who, dice):
    return False if state.laid else max(state.hands[who])


def in_turn(game, state, who, dice):
    return False if state.laid else min(state.hands[who])


OTHERS = {"any cards": anyhow, "the game's bot": table_bot, "always the highest": highest,
          "always the lowest": in_turn}


PRACTICE = {2: 20000, 3: 12000, 4: 10000}


def practised(players: int) -> dict:
    mind = BlindMind(LOOKS, 7)
    mind.practise(Pendulum(players), PRACTICE[players])
    return mind.feels


def pairing(job):
    players, other, reading, seed, games, feels = job
    game, mind, dice = Pendulum(players), BlindMind(LOOKS, seed), random.Random(seed)
    mind.feels = feels
    # everyone here plays alike, so one reading serves every seat
    they, got, took = Reads(), [], []
    # one that thinks as well and remembers how it is played with
    rival, of_me = None, Reads()
    if other == "one like it that reads it":
        rival = BlindMind(LOOKS, seed + 100)
        rival.feels = copy.deepcopy(feels)
    if reading and rival is None:  # it has watched them play among themselves
        for _ in range(WATCHED):
            state = game.start(dice)
            while game.end(state) is None:
                chosen = {who: OTHERS[other](game, state, who, dice)
                          for who in game.choosers(state)}
                for who, way in chosen.items():
                    mind.watch(game, state, who, way, they)
                state = game.after(state, chosen, dice)
    for turn in range(games):
        me, state = turn % players, game.start(dice)
        while (end := game.end(state)) is None:
            chosen = {}
            for who in game.choosers(state):
                if who == me:
                    began = time.perf_counter()
                    chosen[who] = mind.choose(game, game.seen(state, who), who, reads=dict.fromkeys(
                        range(players), they) if reading else None).move
                    took.append(time.perf_counter() - began)
                elif rival is not None:
                    chosen[who] = rival.choose(game, game.seen(state, who), who, reads={
                        me: of_me}).move
                else:
                    chosen[who] = OTHERS[other](game, state, who, dice)
            for who, way in chosen.items():
                if who == me and rival is not None:
                    rival.watch(game, state, who, way, of_me)
                elif who != me:
                    mind.watch(game, state, who, way, they)
            state = game.after(state, chosen, dice)
        got.append(end[me])
    believed = they.believed()
    return players, other, reading, sum(got), len(got), max(believed, key=believed.get), max(took)


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    for name, grid, worth in (
            ("stone counts double", Grid((0.5, 0.25, 1.0), (0.75, 0.5, 0.25), (0.0, 0.75, 0.5)),
             0.5), ("uneven pennies", Grid((1.0, 0.0), (0.0, 0.5)), 1 / 3)):
        loses = []
        for seed in range(5):
            shares = [share for _, share in BlindMind(6000, seed).choose(grid, "both", 0).shares]
            loses.append(worth - min(sum(s * row[at] for s, row in zip(shares, grid.rows,
                                                                       strict=True))
                                     for at in range(len(grid.rows[0]))))
        print(f"{name}: goes {[round(s, 2) for s in shares]}, may be taken advantage of by "
              f"{sum(loses) / len(loses):.3f} at most", flush=True)
    with ProcessPoolExecutor(3) as pool:
        feels = dict(zip(PRACTICE, pool.map(practised, PRACTICE), strict=True))
    jobs = [(players, other, reading, seed, max(games // 4, 1), feels[players])
            for players in PRACTICE
            for other, reading in (("any cards", True), ("the game's bot", False),
                                   ("the game's bot", True), ("always the highest", True),
                                   ("one like it that reads it", False))
            if players == 2 or (reading and other != "always the highest")
            for seed in range(4)]
    found: dict = {}
    with ProcessPoolExecutor(4) as pool:
        for players, other, reading, got, many, guess, slowest in pool.map(pairing, jobs):
            row = found.setdefault((players, other, reading), [0.0, 0, [], 0.0])
            row[0] += got
            row[1] += many
            row[2].append(guess)
            row[3] = max(row[3], slowest)
    for (players, other, reading), (got, many, guesses, slowest) in found.items():
        watched = f", watched for {WATCHED} games before" if reading else ""
        print(f"{players} players, against {other}{watched}: "
              f"{got / many:.2f} of a whole where an even share is {1 / players:.2f} "
              f"({many} games); goes by {guesses}; slowest choice {slowest:.2f} s")


if __name__ == "__main__":
    main()
