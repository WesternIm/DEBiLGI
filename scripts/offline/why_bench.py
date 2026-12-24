"""Is what the mind names as the reason of its move what the move hung on?

The named thing is taken away and another mind, with its own dice and more time, chooses anew; the
same is done with a thing taken at random. ``python why_bench.py rows|chess POSITIONS SEED``"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

from debilgi.games.boards import Rows
from debilgi.games.chess import Chess
from debilgi.play.mind import Mind
from debilgi.play.why import better_by, why, worse_than

THOUGHTS, AGAIN = 800, 1600


def leaves(mind, game, state, place, move, than) -> bool | None:
    """Whether with that thing gone the move is no longer the better one."""
    other = game.without(state, place)
    if other is None or game.end(other) is not None or move not in game.moves(other):
        return None
    return better_by(mind.think(game, other, AGAIN), move, than) < 0.05


def main(what: str, positions: int, seed: int) -> None:
    dice = random.Random(seed)
    if what == "chess":
        game = Chess()
        path = Path(__file__).with_name("chess_mind.json.gz")
        mind, judge = Mind.load(path, seed=seed), Mind.load(path, seed=seed + 1)
    else:
        game, mind, judge = Rows(5, 4, 4), Mind(seed=seed), Mind(seed=seed + 1)
        mind.practise(game, 20), judge.practise(game, 20)
    mind.at_once = judge.at_once = False
    named = named_left = other = other_left = none = only = met = done = 0
    took = 0.0
    while met < positions:
        state = game.start()
        for _ in range(dice.randint(4, 30 if what == "chess" else 9)):
            if game.end(state) is None:
                state = game.after(state, dice.choice(list(game.moves(state))))
        if game.end(state) is not None:
            continue
        thought = mind.think(game, state, THOUGHTS)
        than = worse_than(thought)
        if not than or better_by(thought, thought.move, than) < 0.1 or better_by(
                judge.think(game, state, AGAIN), thought.move, than) < 0.1:
            continue  # anything is as good, or the other mind does not think so to begin with
        met += 1
        since = time.perf_counter()
        told = why(mind, game, state, thought)
        took += time.perf_counter() - since
        only += told.only
        if not told.hangs:
            none += 1
            continue
        # (without the thing it was done to there is no such move at all)
        left = told.hangs[0].instead is None or leaves(
            judge, game, state, told.hangs[0].place, thought.move, than)
        done += told.hangs[0].instead is None
        named, named_left = named + 1, named_left + bool(left)
        rest = [p for p in game.stands(state) if p not in {h.place for h in told.hangs}]
        dice.shuffle(rest)
        for place in rest:
            if (left := leaves(
                    judge, game, state, place, thought.move, than)) is not None:
                other, other_left = other + 1, other_left + left
                break
    print(f"{what}: {met} positions with better and worse moves; a reason in {named}, none "
          f"in {none}; the only move that does not lose {only}; without the named thing the lead "
          f"goes in {named_left} of {named} ({done} done to that very thing), without another in "
          f"{other_left} of {other}; "
          f"{took / met:.2f} s each", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
