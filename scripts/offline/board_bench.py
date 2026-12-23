"""How the mind plays games it knows only the rules of (measures written before the code).

    PYTHONPATH=src python scripts/offline/board_bench.py
"""

from __future__ import annotations

import random
import time

from debilgi.games.boards import Ahead, Chomp, Exact, Fifteen, Heaps, Loses, Rows
from debilgi.play.mind import Mind
from debilgi.play.other import Other


class Anywhere:
    def __init__(self, game, dice) -> None:
        self.game, self.dice = game, dice

    def move(self, state):
        return self.dice.choice(self.game.moves(state))


class Thinking:
    def __init__(self, game, mind) -> None:
        self.game, self.mind, self.took = game, mind, []

    def move(self, state):
        began = time.perf_counter()
        move = self.mind.think(self.game, state).move
        self.took.append(time.perf_counter() - began)
        return move


def play(game, *players) -> tuple[float, ...]:
    state = game.start()
    while (got := game.end(state)) is None:
        state = game.after(state, players[game.turn(state)].move(state))
    return got


def match(game, one, other, games: int) -> str:
    """Won, drawn and lost by ``one``, who begins every second game."""
    got = [play(game, one, other)[0] if n % 2 == 0 else play(game, other, one)[1]
           for n in range(games)]
    return f"{got.count(1.0)} won, {got.count(0.5)} drawn, {got.count(0.0)} lost"


def main() -> None:
    dice = random.Random(7)
    games = (("tic-tac-toe", Rows()), ("nim 3, 4, 5", Heaps(3, 4, 5)), ("the row loses", Loses()),
             ("make fifteen", Fifteen()), ("chomp 5 by 4", Chomp()))
    for name, game in games:
        exact, me = Exact(game, dice), Thinking(game, Mind(seed=4))
        worth = exact.worth(game.start())
        first = sum(play(game, me, exact)[0] for _ in range(50)) / 50
        second = sum(play(game, exact, me)[1] for _ in range(50)) / 50
        print(f"{name}: against a perfect player {first:.2f} of {worth[0]:.2f} going first, "
              f"{second:.2f} of {worth[1]:.2f} going second; against any moves "
              f"{match(game, me, Anywhere(game, dice), 100)}; "
              f"{1000 * sum(me.took) / len(me.took):.0f} ms a move", flush=True)
    four = Rows(7, 6, 4, falls=True)
    me = Thinking(four, Mind(3000, seed=4))
    print("four in a row, 7 by 6: any moves", match(four, me, Anywhere(four, dice), 10),
          "| four moves ahead", match(four, me, Ahead(four, dice, 4), 20),
          f"| {1000 * sum(me.took) / len(me.took):.0f} ms a move", flush=True)
    small = Rows()
    before = Thinking(small, Mind(30, seed=5))
    print("30 thoughts a move, new to the game:", match(small, before, Exact(small, dice), 100))
    mind = Mind(30, seed=5)
    for _ in range(300):
        state, path = small.start(), [small.start()]
        while small.end(state) is None:
            state = small.after(state, mind.think(small, state).move)
            path.append(state)
        mind.remember(small, path, small.end(state))
    print("the same after 300 games with itself:",
          match(small, Thinking(small, mind), Exact(small, dice), 100), flush=True)
    for name, player in (("any moves", Anywhere(small, dice)),
                         ("thinks", Thinking(small, Mind(300, seed=9)))):
        other, hits, even, seen = Other(), 0.0, 0.0, 0
        for _ in range(30):
            state = small.start()
            while small.end(state) is None:
                move = player.move(state)
                if small.turn(state) == 0:
                    expected = other.expects(small, state)
                    hits, even, seen = (hits + expected[move], even + 1 / len(expected), seen + 1)
                    other.saw(small, state, move)
                state = small.after(state, move)
        print(f"reads one who goes by «{name}» as «{other.manner}»; the move made was expected at "
              f"{hits / seen:.2f}, by chance {even / seen:.2f}", flush=True)


if __name__ == "__main__":
    main()
