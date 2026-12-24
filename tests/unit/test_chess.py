"""Chess by the rules alone: what pieces are worth it learns itself."""

from __future__ import annotations

import random

import pytest

from debilgi.games.chess import Chess, position, square
from debilgi.play.mind import Mind, named
from debilgi.play.standing import Standing


def _count(game, state, deep):
    moves = game.moves(state)
    return len(moves) if deep == 1 else sum(
        _count(game, game.after(state, move), deep - 1) for move in moves)


@pytest.mark.parametrize(("fen", "counts"), [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", (20, 400, 8902)),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", (48, 2039)),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", (14, 191, 2812)),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", (6, 264, 9467)),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", (44, 1486)),
])
def test_there_are_as_many_games_as_is_known(fen, counts) -> None:
    game = Chess(fen)
    assert tuple(_count(game, game.start(), deep + 1) for deep in range(len(counts))) == counts


def test_how_a_game_ends() -> None:
    game = Chess()
    assert game.end(position("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")) == (1.0, 0.0)
    assert game.end(position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == (0.5, 0.5)     # no move left
    assert game.end(position("7k/8/6K1/8/8/8/8/6N1 w - - 0 1")) == (0.5, 0.5)     # cannot mate
    assert game.end(position("7k/8/6K1/8/8/8/8/6R1 w - - 100 1")) == (0.5, 0.5)
    state = position("7k/8/6K1/8/8/8/8/6R1 w - - 0 1")
    for turn, move in enumerate([(97, 96), (28, 27), (96, 97), (27, 28)] * 2):
        assert game.end(state) is None, turn
        state = game.after(state, (*move, ""))
    assert game.end(state) == (0.5, 0.5)                                          # the third time


@pytest.fixture
def mind() -> Mind:
    """One that has felt chess out already: what 800 games with itself told it (the bench)."""
    one = Mind(200, seed=2)
    one.standings[named(Chess())] = stands = Standing()
    stands.adds = {"p": 0.17, "n": 0.29, "b": 0.22, "r": 0.47, "q": 0.9}
    return one


def test_what_pieces_are_worth_is_learned() -> None:
    stands = Standing(4)
    stands.practise(Chess(), 150)

    def adds(piece):
        """What one adds, wherever it stands, on the whole."""
        by_place = [worth for what, worth in stands.adds.items()
                    if isinstance(what, tuple) and what[0] == piece]
        return stands.adds[piece] + sum(by_place) / len(by_place)

    assert adds("q") == max(map(adds, "pnbrq")) > 2 * adds("p") > 0


def _taken_for(games) -> float:
    stands = Standing()
    stands.games = games
    stands.weigh()
    return stands.adds["charm"]


def test_a_game_is_one_witness_however_long() -> None:
    """A thing that stood by through one long won game is not worth more for it."""
    others = [([{"stone": 1}], 1.0), ([{"stone": -1}], 0.0)] * 5
    short, long = ([*others, ([{"charm": 1, "stone": 1}] * many, 1.0)] for many in (2, 80))
    assert 0 < _taken_for(long) <= _taken_for(short)


def test_several_who_practised_apart_agree() -> None:
    one, other = Standing(), Standing()
    one.adds, other.adds = {"p": 1.0, "n": 2.0}, {"p": 2.0}
    assert Standing.agreed([one, other]).adds == {"p": 1.5, "n": 1.0}


def test_with_care_nothing_is_left_to_be_taken() -> None:
    stands = Standing(1)
    stands.adds = {"p": 0.2, "n": 0.6, "b": 0.6, "r": 1.0, "q": 1.8}
    game = Chess()
    state = position("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1")
    for _ in range(5):  # (the pawn on d5 is there to be taken, and another stands by it)
        assert square(stands.ahead(game, state)[1]) != "d5"


def test_a_mate_is_found_and_a_queen_is_not_left_hanging(mind, tmp_path) -> None:
    mind.save(tmp_path / "chess.gz")
    kept, game = Mind.load(tmp_path / "chess.gz", thoughts=200, seed=1), Chess()
    assert kept.standings[named(game)].adds == mind.standings[named(game)].adds
    thought = kept.think(game, position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"))
    assert square(thought.move[1]) == "a8" and thought.certain
    # what it learned holds wherever the game began
    other = Chess("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert square(kept.think(other, other.start()).move[1]) == "d5"
    # the queen is attacked by a pawn
    thought = kept.think(game, position(
        "rnbqkb1r/ppp1pppp/5n2/3p4/4Q3/8/PPPP1PPP/RNB1KBNR w KQkq -"), 1000)
    assert square(thought.move[0]) == "e4"


def test_it_beats_one_who_goes_anyhow(mind) -> None:
    game, dice = Chess(), random.Random(3)
    for me in (0, 1):
        state = game.start()
        while (end := game.end(state)) is None:
            state = game.after(state, mind.think(game, state, 60).move if game.turn(state) == me
                               else dice.choice(game.moves(state)))
        assert end[me] == 1.0


@pytest.mark.parametrize("fen", [
    "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",  # the rook could take the king at once
    "8/8/8/8/8/8/8/4R1K1 w - - 0 1"])
def test_a_position_that_cannot_be_is_refused(fen) -> None:
    with pytest.raises(ValueError, match="king"):
        Chess(fen).start()
