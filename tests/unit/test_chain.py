"""Take, bring, let go: what the button does and what belongs where is found out from the end."""

from __future__ import annotations

import random

import pytest

from debilgi.games.carry import BLUE, HOLE, NEST, RED, Carry, carried
from debilgi.games.drive import Drive, driven
from debilgi.play.chain import Chain
from debilgi.play.hand import Driver, Hand

TWO = {"pairs": ((RED, HOLE), (BLUE, NEST))}
SWAPPED = {"pairs": ((RED, NEST), (BLUE, HOLE))}


def _hand(seed: int, **mouse) -> Driver:
    """A hand that can drive, and has never carried anything."""
    mind = Driver(Hand(40.0))
    mind.begin()
    driven(mind, Drive(seed=seed, kind="pop", **mouse), 40, random.Random(seed))
    return Driver(mind.hand, Chain(mind.reflex.lead, mind.reflex.body),
                  miss=mind.miss, usual=mind.usual)


def _tens(mind: Driver, tens: int, seed: int, **game) -> list[int]:
    ground, dice = Carry(seed=seed, **game), random.Random(seed)
    mind.begin()
    return [sum(carried(mind, ground, 10, dice)) for _ in range(tens)]


@pytest.mark.parametrize("game", [
    {}, TWO, {"click": True}, {"click": True, **TWO}, {**TWO, "window": (1920, 1080)}])
def test_it_finds_out_what_to_do(game) -> None:
    mouse = {"window": game["window"]} if "window" in game else {}
    assert _tens(_hand(3, **mouse), 3, 3, **game)[-1] >= 9


def test_places_that_changed_are_learnt_anew() -> None:
    mind = _hand(4)
    assert _tens(mind, 3, 4, **TWO)[-1] == 10
    assert _tens(mind, 3, 14, **SWAPPED)[-1] >= 9


def test_what_was_learnt_is_kept_for_another(tmp_path) -> None:
    mind = _hand(6)
    _tens(mind, 2, 6, **TWO)
    mind.save(tmp_path)
    other = Driver.load(tmp_path)
    assert other.reflex.came == mind.reflex.came
    assert _tens(other, 1, 16, **TWO) == [10]


def test_a_thing_that_slipped_is_gone_back_for() -> None:
    ground, dice, mind = Carry(seed=5, slip=0.03), random.Random(5), _hand(5)
    mind.begin()
    assert sum(carried(mind, ground, 40, dice)[10:]) >= 27


def test_what_goes_along_is_with_me_and_a_still_pointer_shows_nothing() -> None:
    from debilgi.play.sight import Seen

    chain, size = Chain(), (0.1, 0.1)

    def see(x: float, thing: float) -> None:
        chain.look([Seen(thing, 0.5, RED, size), Seen(0.9, 0.9, HOLE, size)])
        chain.follow(x, 0.5)

    see(0.2, 0.2)
    see(0.21, 0.21)
    assert chain.held is None  # (it has not gone far enough to tell)
    see(0.4, 0.4)
    assert chain.held is not None and chain.held.look == RED
    see(0.6, 0.4)
    assert chain.held is None and chain.upset
