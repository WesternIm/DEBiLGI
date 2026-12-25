"""How the mind plays chess, knowing only the rules (measures written before the code).

    python scripts/offline/chess_bench.py [games to learn from] [thoughts a move] [where to keep it]

Three practise apart (about nine minutes), each ``games`` games anyhow and 3 for every 10 of those
with care, and the mind plays by what they agree on.
"""

from __future__ import annotations

import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from debilgi.games.chess import Chess
from debilgi.play.mind import Mind, named
from debilgi.play.standing import Standing

GAME = Chess()
BOOK = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}   # what the textbook says; for others only


def anyhow(state, dice):
    return dice.choice(GAME.moves(state))


def _counted(board: str) -> int:
    return sum((1 if c.isupper() else -1) * BOOK[c.lower()] for c in board if c.isalpha())


def ahead(state, dice, deep=1, low=-9e9, high=9e9, top=True):
    """One that looks so many half moves ahead and counts pieces by the textbook."""
    side = 1 if state.turn == 0 else -1
    best, moves = [], GAME.moves(state)
    dice.shuffle(moves)
    for move in moves:
        then = GAME.after(state, move)
        end = GAME.end(then)
        if end is not None:
            worth = (end[state.turn] - 0.5) * 2000
        elif deep == 1:
            worth = side * _counted(then.board)
        else:
            worth = -ahead(then, dice, deep - 1, -high, -low, False)
        if worth > low:
            low, best = worth, move
        if low >= high:
            break
    return (best or moves[0]) if top else low


OTHERS = {"any moves": anyhow,
          "one half move ahead": lambda s, d: ahead(s, d, 1),
          "two half moves ahead": lambda s, d: ahead(s, d, 2),
          "three half moves ahead": lambda s, d: ahead(s, d, 3)}


def play(job):
    other, seed, thoughts, standings = job
    mind, dice, took = Mind(thoughts, seed), random.Random(seed), []
    mind.standings = standings
    state = GAME.start()
    while (end := GAME.end(state)) is None:
        if GAME.turn(state) == seed % 2:
            began = time.perf_counter()
            state = GAME.after(state, mind.think(GAME, state).move)
            took.append(time.perf_counter() - began)
        else:
            state = GAME.after(state, OTHERS[other](state, dice))
    return other, end[seed % 2], max(took)


def practised(job) -> Standing:
    seed, games = job
    mind = Mind(seed=seed)
    mind.feel_out(GAME, games)
    stands = mind.standings[named(GAME)]
    stands.games = []
    return stands


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    thoughts = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    mind, began = Mind(seed=2), time.perf_counter()
    with ProcessPoolExecutor(3) as pool:  # three learn apart, and it goes by what they agree on
        mind.standings[named(GAME)] = Standing.agreed(tuple(
            pool.map(practised, [(seed, games) for seed in (31, 32, 33)])))
    if len(sys.argv) > 3:
        mind.save(Path(sys.argv[3]))
    adds = mind.standings[named(GAME)].adds
    print(f"{games} games with itself in {time.perf_counter() - began:.0f} s; a piece adds:",
          {kind: round(adds[kind], 2) for kind in "pnbrq"})
    print("a pawn adds beside that, by how far it has gone:", [
        round(sum(adds.get(("p", row * 10 + line), 0.0) for line in range(1, 9)) / 8, 2)
        for row in range(8, 2, -1)], flush=True)
    jobs = [(other, seed, thoughts, mind.standings) for other in OTHERS for seed in range(20)]
    found: dict = {}
    with ProcessPoolExecutor(4) as pool:
        for other, got, longest in pool.map(play, jobs):
            found.setdefault(other, []).append((got, longest))
            if len(found[other]) == 20:
                ends = [got for got, _ in found[other]]
                print(f"against {other}: {ends.count(1.0)} won, {ends.count(0.5)} drawn, "
                      f"{ends.count(0.0)} lost; the longest move took "
                      f"{max(took for _, took in found[other]):.1f} s", flush=True)


if __name__ == "__main__":
    main()
