"""«Why did you move so?» is answered by what the move does not outlive."""

from __future__ import annotations

from pathlib import Path

from debilgi.games.boards import Rows
from debilgi.games.chess import Chess, position, square
from debilgi.play.mind import Mind
from debilgi.play.why import in_words, why

KEPT = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "chess_mind.json.gz"


def laid(game, *marks):
    """Marks put one after another, the first player's first."""
    state = game.start()
    for cell in marks:
        state = game.after(state, cell)
    return state


def places(told, mine):
    return {hang.place for hang in told.hangs if hang.mine is mine}


def test_a_row_is_stopped_because_of_what_stands_in_it():
    game, mind = Rows(), Mind(thoughts=800, seed=3)
    state = laid(game, 0, 4, 1)   # x x . / . o .
    thought = mind.think(game, state)
    assert thought.move == 2
    told = why(mind, game, state, thought)
    assert told.only and places(told, mine=False) == {(0, 0), (1, 0)}


def test_what_is_taken_is_the_reason_of_taking():
    game, mind = Chess(), Mind.load(KEPT, thoughts=300, seed=3)
    state = position("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    thought = mind.think(game, state)
    assert square(thought.move[1]) == "d5"
    told = why(mind, game, state, thought, 200)
    assert square(told.hangs[0].place) == "d5" and told.hangs[0].instead is None


def test_the_mind_keeps_nothing_of_the_games_that_were_not():
    game, mind = Rows(), Mind(thoughts=300, seed=3)
    state = laid(game, 0, 4, 1)
    thought = mind.think(game, state)
    before = {name: dict(kept) for name, kept in mind.memory.items()}
    why(mind, game, state, thought)
    assert mind.memory == before


def test_it_is_said_in_words():
    game, mind = Rows(), Mind(seed=3)
    state = laid(game, 0, 4, 8)   # the two corners: a corner now would lose
    told = why(mind, game, state, mind.think(game, state))
    words = in_words(told, lambda place, mine: f"{'моя' if mine else 'твоя'} {place}", str)
    assert "твоя (0, 0)" in words and "твоя (2, 2)" in words


def test_it_tells_what_would_have_come_of_another_move():
    game, mind = Rows(), Mind(seed=3)
    state = laid(game, 0, 4, 8)
    told = why(mind, game, state, mind.think(game, state))
    assert told.otherwise.sure and told.otherwise.worth == 0
    assert told.otherwise.move in {2, 6}   # a corner: then the other makes a fork
    words = in_words(told, lambda place, mine: str(place), str)
    assert f"Если бы я пошёл {told.otherwise.move}" in words and "я бы проиграл" in words
