"""How far the mind knows itself (chess): is it right as often as its record says, and does it
play as well when it stops counting where its record says that will do.

    python scripts/offline/self_bench.py [games]

The first part plays half of the games counting everything out and compares what the record of
one half foretells with what came of the other. The second plays the mind against itself, one
side stopping early and the other never.
"""

from __future__ import annotations

import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from debilgi.games.chess import Chess
from debilgi.play.mind import Mind, named
from debilgi.play.myself import Myself

GAME, KEPT, THOUGHTS = Chess(), Path(__file__).with_name("chess_mind.json.gz"), 500


def _mind(seed: int, at_once: bool) -> Mind:
    mind = Mind.load(KEPT, thoughts=THOUGHTS, seed=seed)
    mind.at_once = at_once
    return mind


def _opened(dice: random.Random):
    state = GAME.start()
    for _ in range(4):
        state = GAME.after(state, dice.choice(GAME.moves(state)))
    return state


def counted(seed: int) -> list[tuple[str, float, bool]]:
    """What each part held for best over a game counted out in full, and whether it was so."""
    mind, met, state = _mind(seed, False), [], _opened(random.Random(seed))
    of_me = mind.myself[named(GAME)] = Myself()
    saw = of_me.saw
    of_me.saw = lambda *one: (met.append(one), saw(*one))
    for _ in range(60):
        if GAME.end(state) is not None:
            break
        state = GAME.after(state, mind.think(GAME, state).move)
    return met


def duel(seed: int) -> tuple[float, list[float], list[int]]:
    minds, state = (_mind(seed, True), _mind(seed + 500, False)), _opened(random.Random(seed // 2))
    took, moves = [0.0, 0.0], [0, 0]
    while (end := GAME.end(state)) is None:
        who = GAME.turn(state) ^ seed % 2
        began = time.perf_counter()
        state = GAME.after(state, minds[who].think(GAME, state).move)
        took[who] += time.perf_counter() - began
        moves[who] += 1
    return end[seed % 2], took, moves


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    with ProcessPoolExecutor(4) as pool:
        played = list(pool.map(counted, range(games)))
        me, foretold = Myself(), defaultdict(list)
        for one in played[::2]:
            for part, clearly, so in one:
                me.saw(part, clearly, so)
        for one in played[1::2]:
            for part, clearly, so in one:
                if (chance := me.relies(part, clearly)) > 0:
                    foretold[int(chance * 10)].append(so)
        for tenth, so in sorted(foretold.items()):
            print(f"relied on from {tenth / 10:.1f}: {sum(so) / len(so):.2f} right "
                  f"of {len(so)}", flush=True)
        ends = list(pool.map(duel, range(games)))
    each = [sum(took[who] for _, took, _ in ends) / sum(moves[who] for _, _, moves in ends)
            for who in (0, 1)]
    print(f"stopping early against counting it all: {sum(got for got, *_ in ends)} of {games}, "
          f"{each[0]:.2f} s a move against {each[1]:.2f}")


if __name__ == "__main__":
    main()
