"""Why a move wins is found by the mind itself, and helps on boards it has not seen."""

from __future__ import annotations

import ast
import random

from debilgi.games.boards import Exact, Loses, Rows
from debilgi.play.mind import Mind, named
from debilgi.play.reasons import FREE, MINE, Reasons, decided


def _games(game, times, dice):
    for _ in range(times):
        states = [game.start()]
        while game.end(states[-1]) is None:
            states.append(game.after(states[-1], dice.choice(game.moves(states[-1]))))
        yield states


def _learned(game, times, seed=1) -> Reasons:
    reasons = Reasons(seed)
    for states in _games(game, times, random.Random(seed)):
        reasons.learn(game, states)
    return reasons


def test_every_row_is_found_and_nothing_else() -> None:
    reasons = _learned(Rows(), 60)
    assert len(reasons.known) == 12 and all(one.wins for one in reasons.known.values())
    assert all(one.held == one.met and [what for _, what in one.stands] == [MINE, MINE]
               for one in reasons.known.values())
    # where the row loses the same rows are found as what to keep from
    assert not any(one.wins for one in _learned(Loses(), 60).known.values())


def test_a_reason_says_of_every_position_what_is_so() -> None:
    game, reasons, told = Rows(), _learned(Rows(), 60), 0
    for states in _games(game, 200, random.Random(9)):
        for state in states[:-1]:
            places, me = game.places(state), game.turn(state)
            for move in game.moves(state):
                said = reasons.stand(places, game.lands(state, move), me, 1, True) is not None
                assert said == (decided(game, state, move, 1) is True)
                told += said
    assert told > 100


def test_two_ways_at_once_are_taken_apart_too() -> None:
    #  x . .      a corner, and two ways to win that one answer cannot stop
    #  . o .
    #  o . x
    game, state = Rows(), ("x...o.o.x", 6, 0)
    assert decided(game, state, 2, 1) is None and decided(game, state, 2, 2) is True
    for seed in range(5):
        reason = Reasons(seed).explain(game, state, 2, 2)
        stands = dict(reason.stands)
        # both corners of its own and the two places between them ...
        assert {far for far, what in stands.items() if what == MINE} == {(-2, 0), (0, 2)}
        assert stands.pop((-1, 0)) == stands.pop((0, 1)) == FREE
        # ... and where a thing of the other's would let them answer with a win of their own
        for far, what in stands.items():
            if what == FREE:
                other = game.lay(state, (2 + far[0], far[1]), 1)
                assert decided(game, other, 2, 2) is not True


def test_what_held_elsewhere_is_tried_and_thrown_out_where_it_fails() -> None:
    three, four = _learned(Rows(), 60), Reasons(2)
    four.borrow([three])
    assert len(four.known) == 12
    game = Rows(5, 4, 4)
    for states in _games(game, 60, random.Random(4)):
        four.learn(game, states)
    assert all(len(one.stands) == 3 for one in four.known.values() if one.met >= 5)
    assert sum(len(one.stands) == 3 for one in four.known.values()) == 16


def test_what_a_small_board_taught_helps_on_a_larger_one(tmp_path) -> None:
    small, large = Rows(5, 4, 4), Rows(7, 6, 4)
    taught, fresh = Mind(60, seed=1), Mind(60, seed=2)
    for states in _games(small, 40, random.Random(1)):
        taught.reflect(small, states)
    taught.practise(small, 6, 200)
    taught.save(tmp_path / "mind.gz")
    kept = Mind.load(tmp_path / "mind.gz", thoughts=60, seed=1)
    assert kept.reasons[named(small)].known.keys() == taught.reasons[named(small)].known.keys()
    assert kept.reasons[named(small)].hunch.told == taught.reasons[named(small)].hunch.told
    got = 0.0
    for turn in range(16):
        state = large.start()
        while (end := large.end(state)) is None:
            mine = large.turn(state) == turn % 2
            state = large.after(state, (kept if mine else fresh).think(large, state).move)
        got += end[turn % 2]
    assert got >= 10


def test_a_board_whose_places_are_jumbled_does_not_fool_it() -> None:
    class Jumbled(Rows):
        """The same game, and where things stand says nothing of how they hang together."""

        def __init__(self) -> None:
            super().__init__()
            places = list(self.where)
            random.Random(8).shuffle(places)
            self.where = tuple(places)

    game, mind = Jumbled(), Mind(1000, seed=3)
    for states in _games(game, 60, random.Random(5)):
        mind.reflect(game, states)
    exact = Exact(game, random.Random(6))
    for first in (True, False) * 5:
        state = game.start()
        while (end := game.end(state)) is None:
            mine = (game.turn(state) == 0) == first
            state = game.after(state, mind.think(game, state).move if mine else exact.move(state))
        assert end == (0.5, 0.5)
    for name, end in mind.sure[named(game)].items():
        assert exact.worth(ast.literal_eval(name)) == end


class _Three(Rows):
    """The same board for three, each with a mark of their own."""

    players = 3

    def after(self, state, move):
        board, _last, who = state
        return (board[:move] + "xoz"[who] + board[move + 1:], move, (who + 1) % 3)

    def end(self, state):
        board, last, _who = state
        won = last >= 0 and any(all(board[cell] == board[last] for cell in line)
                                for line in self.lines[last])
        if won:
            return tuple(float(mark == board[last]) for mark in "xoz")
        return (1 / 3,) * 3 if "." not in board else None

    def places(self, state):
        return {at: {"x": 0, "o": 1, "z": 2}.get(mark)
                for at, mark in zip(self.where, state[0], strict=True)}

    def lay(self, state, place, whose):
        cell = place[0] + place[1] * self.wide
        mark = "." if whose is None else "xoz"[whose]
        return (state[0][:cell] + mark + state[0][cell + 1:], *state[1:])


def test_a_win_among_three_is_taken_apart_the_same() -> None:
    game = _Three(4, 4, 3)
    for me, board in enumerate(("xx..ooz.z.......", "oo..zzx.x.......", "zz..xxo.o.......")):
        found = Reasons(seed=1).explain(game, (board, 9, me), 2, 1)
        assert found is not None and found.wins
        assert set(found.stands) == {((-1, 0), MINE), ((-2, 0), MINE)}


def test_two_threats_at_once_are_seen_with_no_reason_of_their_own() -> None:
    small, large = Rows(5, 4, 4), Rows(7, 6, 4)
    mind = Mind(3, 1)
    for states in _games(small, 40, random.Random(1)):
        mind.reflect(small, states)
    #  . . . . . . .     two of its own with room on both sides: a third beside them wins,
    #  . . x x . . .     whatever is answered
    state = ("......." "..xx..." "......." "......." "......." "....oo.", 40, 0)
    thought = mind.think(large, state)
    assert thought.certain and thought.worth == 1 and thought.move in {8, 11}
    # where the other wins first it is none
    state = ("......." "..xx..." "......." "......." "......." "...ooo.", 40, 0)
    assert mind.think(large, state).worth != 1
