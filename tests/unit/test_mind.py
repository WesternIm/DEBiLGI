"""The mind plays by the rules alone, and reads who it plays with."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

import debilgi.play as play_package
from debilgi.games.boards import Chomp, Exact, Fifteen, Heaps, Loses, Rows
from debilgi.play.mind import Mind
from debilgi.play.other import Other


def _play(game, *players):
    state = game.start()
    while (got := game.end(state)) is None:
        state = game.after(state, players[game.turn(state)](state))
    return got


def _mind(game, mind):
    return lambda state: mind.think(game, state).move


def test_the_mind_knows_no_game() -> None:
    for file in Path(play_package.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [
                a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any("debilgi.games" in name for name in names), file.name


@pytest.mark.parametrize("game", [
    Rows(), Heaps(3, 4, 5), Loses(), Fifteen(), Chomp(4, 3)], ids=lambda g: type(g).__name__)
def test_it_gives_nothing_away_to_a_perfect_player(game) -> None:
    exact, me = Exact(game, random.Random(1)), _mind(game, Mind(seed=2))
    worth = exact.worth(game.start())
    for _ in range(4):
        assert _play(game, me, exact.move)[0] == worth[0]
        assert _play(game, exact.move, me)[1] == worth[1]


def test_a_win_at_hand_is_taken_and_is_certain() -> None:
    game = Rows()
    thought = Mind(seed=0).think(game, ("xx.oo....", 4))
    assert (thought.move, thought.worth, thought.certain) == (2, 1.0, True)


def test_names_mean_nothing_to_it() -> None:
    class Renamed(Rows):
        def moves(self, state):
            return [f"q{(m * 7 + 3) % 9}" for m in super().moves(state)]

        def after(self, state, move):
            return super().after(state, next(
                m for m in range(9) if (m * 7 + 3) % 9 == int(move[1:])))

    game = Renamed()
    exact, me = Exact(game, random.Random(3)), _mind(game, Mind(seed=2))
    assert all(_play(game, me, exact.move)[0] == 0.5 for _ in range(4))


def test_what_it_thought_through_it_keeps(tmp_path) -> None:
    game, mind = Rows(), Mind(30, seed=5)
    for _ in range(150):
        state, path = game.start(), [game.start()]
        while game.end(state) is None:
            state = game.after(state, mind.think(game, state).move)
            path.append(state)
        mind.remember(path, game.end(state))
    mind.save(tmp_path / "mind.gz")
    exact = Exact(game, random.Random(3))

    def lost(one) -> int:
        return sum(_play(game, exact.move, _mind(game, one))[1] == 0 for _ in range(60))
    kept = Mind.load(tmp_path / "mind.gz", thoughts=30, seed=6)
    assert kept.memory == mind.memory and kept.sure == mind.sure
    assert lost(kept) < lost(Mind(30, seed=6))


def test_a_manner_is_noticed_and_so_is_its_change() -> None:
    game, dice = Rows(), random.Random(4)
    other = Other()

    def watch(player, games) -> None:
        for _ in range(games):
            state = game.start()
            while game.end(state) is None:
                mine = game.turn(state) == 0
                move = player(state) if mine else dice.choice(game.moves(state))
                if mine:
                    other.saw(game, state, move)
                state = game.after(state, move)
    order = [2, 5, 0, 7, 4, 1, 8, 3, 6]
    watch(lambda state: min(game.moves(state), key=order.index), 6)
    assert other.manner == "likes"
    expected = other.expects(game, game.start())
    assert max(expected, key=expected.get) == 2
    watch(_mind(game, Mind(300, seed=8)), 8)
    assert other.manner == "thinks"
