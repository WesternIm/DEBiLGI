"""Whether what the mind understood on a small board helps on a larger one (measures written before
the code).

    python scripts/offline/patterns_bench.py

It finds why moves win on a board 5 by 4 and plays there with itself; then it plays on one 7 by 6
against the same mind that understood nothing, with as many thoughts and with as much time.
"""

from __future__ import annotations

import copy
import random
import time
from concurrent.futures import ProcessPoolExecutor

from debilgi.games.boards import Exact, Loses, Rows
from debilgi.play.mind import Mind, named
from debilgi.play.reasons import MINE, Reasons

THOUGHTS = 100
GAMES = 4


def at_random(game, times, dice):
    for _ in range(times):
        states = [game.start()]
        while game.end(states[-1]) is None:
            states.append(game.after(states[-1], dice.choice(game.moves(states[-1]))))
        yield states


class Plain(Mind):
    """The same mind that does not look for reasons."""

    def _reasons_of(self, game):
        return None


class NoForks(Mind):
    """The same mind, with the same reasons, that sees one threat at a time."""

    forks = False


def larger(job):
    falls, seed, longer = job
    small, large = Rows(5, 4, 4, falls=falls), Rows(7, 6, 4, falls=falls)
    mind, plain = Mind(THOUGHTS, seed), Plain(int(THOUGHTS * longer), seed + 50)
    for states in at_random(small, 40, random.Random(seed)):
        mind.reflect(small, states)
    mind.practise(small, 12)
    if not longer:
        plain = NoForks(THOUGHTS, seed + 50)
        plain.reasons = copy.deepcopy(mind.reasons)
    got, took, many = 0.0, [0.0, 0.0], [0, 0]
    for turn in range(GAMES):
        state = large.start()
        while (end := large.end(state)) is None:
            who = int(large.turn(state) != turn % 2)
            began = time.perf_counter()
            state = large.after(state, (plain if who else mind).think(large, state).move)
            took[who] += time.perf_counter() - began
            many[who] += 1
        got += end[turn % 2]
    return got, took[0] / many[0], took[1] / many[1]


def drawn(reason) -> str:
    """How things stand around the move (*): x its own, o the other's, _ free."""
    things = dict(reason.stands) | {(0, 0): "move"}
    signs = {MINE: "x", "theirs": "o", "free": "_", "move": "*"}
    xs, ys = [x for x, _ in things], [y for _, y in things]
    return " / ".join(
        "".join(signs.get(things.get((x, y)), ".") for x in range(min(xs), max(xs) + 1))
        for y in range(min(ys), max(ys) + 1))


def main() -> None:
    for name, game in (("tic-tac-toe", Rows()), ("the row loses", Loses())):
        reasons = Reasons(1)
        for states in at_random(game, 100, random.Random(1)):
            reasons.learn(game, states)
        print(f"{name}: {len(reasons.known)} reasons, all held "
              f"{sum(one.held for one in reasons.known.values())} times of "
              f"{sum(one.met for one in reasons.known.values())}:",
              ", ".join(drawn(one) for one in reasons.known.values()))
    fork = Reasons(1).explain(Rows(), ("x...o.o.x", 6, 0), 2, 2)
    print("two ways at once:", drawn(fork))
    for kind, one in (("with reasons", Mind), ("without", Plain)):
        lost = 0
        for seed in range(6):
            game, mind = Rows(), one(300, seed)
            exact = Exact(game, random.Random(seed))
            for states in at_random(game, 60, random.Random(5)):
                mind.reflect(game, states)
            for turn in range(10):
                state = game.start()
                while (end := game.end(state)) is None:
                    state = game.after(state, mind.think(game, state).move
                                       if game.turn(state) == turn % 2 else exact.move(state))
                lost += end[turn % 2] == 0
            assert all(exact.worth(eval(at, {})) == end  # noqa: S307
                       for at, end in mind.sure[named(game)].items())
        print(f"tic-tac-toe, 300 thoughts, {kind}: lost {lost} of 60 to a perfect player")
    with ProcessPoolExecutor(4) as pool:
        for falls in (False, True):
            for longer in (1, 2, 0):
                found = list(pool.map(larger, [(falls, seed, longer) for seed in range(24)]))
                print(f"four in a row, {'falling' if falls else 'anywhere'}, 5 by 4 to 7 by 6, "
                      f"against {f'{longer} times the thoughts' if longer else 'no forks'}: "
                      f"{sum(one[0] for one in found):g} of {len(found) * GAMES}; "
                      f"{1000 * sum(one[1] for one in found) / len(found):.0f} ms a move against "
                      f"{1000 * sum(one[2] for one in found) / len(found):.0f}", flush=True)


if __name__ == "__main__":
    main()
