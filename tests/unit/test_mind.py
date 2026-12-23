"""The mind plays by the rules alone, and reads who it plays with."""

from __future__ import annotations

import ast
import gzip
import json
import random
from pathlib import Path

import pytest

import debilgi.play as play_package
from debilgi.games.boards import Chomp, Exact, Fifteen, Heaps, Loses, Rows
from debilgi.play.mind import Mind, named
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
    thought = Mind(seed=0).think(game, ("xx.oo....", 4, 0))
    assert (thought.move, thought.worth, thought.certain) == (2, 1.0, True)


def test_names_mean_nothing_to_it() -> None:
    class Renamed(Rows):
        def moves(self, state):
            return [f"q{(m * 7 + 3) % 9}" for m in super().moves(state)]

        def after(self, state, move):
            return super().after(state, next(
                m for m in range(9) if (m * 7 + 3) % 9 == int(move[1:])))

        def lands(self, state, move):
            return next(at for m, at in enumerate(self.where) if (m * 7 + 3) % 9 == int(move[1:]))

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
        mind.remember(game, path, game.end(state))
    mind.save(tmp_path / "mind.gz")
    exact = Exact(game, random.Random(3))

    def lost(one) -> int:
        return sum(_play(game, exact.move, _mind(game, one))[1] == 0 for _ in range(60))
    kept = Mind.load(tmp_path / "mind.gz", thoughts=30, seed=6)
    assert kept.memory == mind.memory and kept.sure == mind.sure
    assert lost(kept) < lost(Mind(30, seed=6))


class Paths:
    """Places with ways between them, back and forth too; some places end the game."""

    players = 2

    def __init__(self, seed: int, places: int = 14) -> None:
        dice = random.Random(seed)
        self.ways = {at: tuple(sorted({(at + 1) % places, *dice.sample(range(places), 2)} - {at}))
                     for at in range(places)}
        self.ends = {at: dice.choice(((1.0, 0.0), (0.0, 1.0)))
                     for at in dice.sample(range(1, places), 3)}

    def start(self):
        return (0, 0)

    def turn(self, state):
        return state[1]

    def moves(self, state):
        return self.ways[state[0]]

    def after(self, state, move):
        return (move, 1 - state[1])

    def end(self, state):
        return self.ends.get(state[0])

    def exact(self):
        """How every place ends when both play well; where neither can win, it goes on for ever."""
        places = [(at, turn) for at in self.ways for turn in (0, 1)]
        known = {state: self.end(state) for state in places if self.end(state)}
        while True:
            new = {}
            for state in places:
                if state in known:
                    continue
                ends = [known.get(self.after(state, move)) for move in self.moves(state)]
                if any(end and end[state[1]] == 1 for end in ends):
                    new[state] = (1.0 - state[1], float(state[1]))
                elif all(ends):
                    new[state] = ends[0]
            if not new:
                return known
            known.update(new)


def test_a_way_that_comes_back_is_no_end_and_no_certainty() -> None:
    won = 0
    for seed in range(40):
        game, mind = Paths(seed), Mind(400, seed=1)
        exact = game.exact()
        for at in game.ways:
            if game.end((at, 0)):
                continue
            thought = mind.think(game, (at, 0))
            if exact.get((at, 0)) == (1.0, 0.0):
                won += 1
                assert exact[game.after((at, 0), thought.move)] == (1.0, 0.0)
        for name, end in mind.sure.get(named(game), {}).items():
            assert exact.get(ast.literal_eval(name)) == end
    assert won > 100


def test_what_one_game_taught_is_not_said_of_another(tmp_path) -> None:
    assert len({named(g) for g in (Rows(), Loses(), Rows(4), Rows(4, falls=True))}) == 4
    assert named(Rows()) == named(Rows(3, 3))
    mind, dice = Mind(400, seed=2), random.Random(1)
    _play(Rows(), _mind(Rows(), mind), _mind(Rows(), mind))
    exact = Exact(Loses(), dice)
    assert mind.sure and named(Loses()) not in mind.sure
    assert all(_play(Loses(), exact.move, _mind(Loses(), mind))[1] > 0 for _ in range(10))
    for name, end in mind.sure[named(Loses())].items():
        assert exact.worth(ast.literal_eval(name)) == end
    # what was kept before without the rules it was met under is not relied on
    with gzip.open(tmp_path / "old.gz", "wt", encoding="utf-8") as file:
        json.dump({"version": 1, "memory": {"x": [1, 1, 0]}, "sure": {"y": [1, 0]}}, file)
    old = Mind.load(tmp_path / "old.gz")
    assert not old.memory and not old.sure


def test_with_no_time_to_look_a_certain_loss_is_not_chosen() -> None:
    class Doors:
        """Ten doors, and behind all but one the game is lost."""

        players = 2

        def start(self):
            return -1

        def turn(self, state):
            return 0 if state < 0 else 1

        def moves(self, state):
            return range(10)

        def after(self, state, move):
            return move

        def end(self, state):
            return None if state < 0 else (float(state == 7), float(state != 7))

    for seed in range(200):
        thought = Mind(3, seed=seed).think(Doors(), -1)
        assert not (thought.certain and thought.worth == 0)


def test_a_manner_is_noticed_and_so_is_its_change() -> None:
    game, other, across = Rows(), Other(), Mind(60, seed=3)

    def watch(player, games) -> None:
        for n in range(games):
            state = game.start()
            while game.end(state) is None:
                mine = game.turn(state) == n % 2
                move = player(state) if mine else across.think(game, state).move
                if mine:
                    other.saw(game, state, move)
                state = game.after(state, move)
    order = [2, 5, 0, 7, 4, 1, 8, 3, 6]
    watch(lambda state: min(game.moves(state), key=order.index), 6)
    expected = other.expects(game, game.start())
    assert other.manner == "likes" and max(expected, key=expected.get) == 2
    watch(_mind(game, Mind(300, seed=8)), 8)
    assert other.manner == "thinks"


def test_going_over_its_games_finds_the_move_no_quick_look_finds() -> None:
    """Where a row loses, the middle is the only first move that holds, and by a quick look it is
    the worst of all."""
    game, mind = Loses(), Mind(100, seed=3)
    exact = Exact(game, random.Random(3))
    assert mind.think(game, game.start()).move != 4
    for _ in range(30):
        states = [game.start()]
        while (got := game.end(states[-1])) is None:
            state = states[-1]
            move = exact.move(state) if game.turn(state) else mind.think(game, state).move
            states.append(game.after(state, move))
        mind.remember(game, states, got)
    assert mind.think(game, game.start()).move == 4
    for at, end in mind.sure[named(game)].items():
        assert exact.worth(ast.literal_eval(at)) == end
