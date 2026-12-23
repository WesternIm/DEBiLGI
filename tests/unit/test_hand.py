"""Driving a pointer: what a push does is found out, a movement is thrown whole and gets exact."""

from __future__ import annotations

import random

import pytest

from debilgi.games.drive import Drive, driven
from debilgi.play.hand import Driver, Hand


def _lived(trials: int, mind: Driver | None = None, seed: int = 1, **setting):
    mind, game = mind or Driver(Hand(40.0)), Drive(seed=seed, **{"kind": "pop", **setting})
    mind.begin()
    threw = len(mind.log)
    log = driven(mind, game, trials, random.Random(seed))
    return mind, log, mind.log[threw:]


def _hits(log) -> int:
    return sum(right for _, right, *_ in log)


@pytest.mark.parametrize("mouse", [
    {}, {"gain": 0.33}, {"gain": 3.0}, {"upside": True, "turned": 30.0}, {"camera": True},
    {"quicker": 1.0}, {"window": (1920, 1080)}, {"lag": 9},
], ids=str)
def test_it_learns_any_mouse_from_nothing(mouse) -> None:
    mind, *_ = _lived(20, **mouse)
    _, log, _ = _lived(20, mind, seed=2, **mouse)
    assert _hits(log) >= 19


def test_every_repeat_makes_it_more_exact_and_one_throw_is_enough() -> None:
    mind, _, first = _lived(10)
    _lived(30, mind, seed=2)
    _, log, last = _lived(20, mind, seed=3)
    assert sum(last) / len(last) < 0.06 < 0.5 * sum(first) / len(first) + 0.06
    assert len(last) == 20  # one throw for each target
    assert all(took - least <= 3 for _, _, took, least in log)


@pytest.mark.parametrize("change", [
    {"gain": 0.33}, {"gain": 3.0}, {"upside": True}, {"turned": 30.0}, {"lag": 9},
    {"window": (1920, 1080)},
], ids=str)
def test_a_mouse_that_was_changed_is_learnt_anew(change) -> None:
    mind, *_ = _lived(60)
    _lived(30, mind, seed=2, **change)
    assert _hits(_lived(20, mind, seed=3, **change)[1]) >= 18


def test_a_view_that_turns_is_driven_by_what_was_learnt_with_a_pointer() -> None:
    mind, *_ = _lived(40)
    _, log, threw = _lived(20, mind, seed=2, camera=True)
    assert _hits(log) == 20 and len(threw) <= 21


def test_a_flying_target_is_hit() -> None:
    mind, *_ = _lived(50, kind="fly", speed=5.0)
    assert _hits(_lived(20, mind, seed=2, kind="fly", speed=5.0)[1]) >= 18


def test_what_was_learnt_can_be_given_to_another(tmp_path) -> None:
    mind, *_ = _lived(60)
    mind.save(tmp_path)
    _, log, threw = _lived(10, Driver.load(tmp_path), seed=2)
    assert _hits(log) == 10 and len(threw) == 10


def test_pushes_that_do_nothing_are_no_mouse() -> None:
    hand = Hand(40.0)
    for turn in range(60):
        hand.learn([(0.0, 0.0)])
        hand.sent.append((40.0 * (-1) ** turn, 0.0))
    assert not hand.known


def test_a_push_against_an_edge_teaches_nothing() -> None:
    def pushed(edge: bool) -> Hand:
        hand, dice, before = Hand(40.0, calm=1e-6), random.Random(1), (0.0, 0.0)
        for turn in range(80):
            push = hand.sent[-2]
            did = (-0.001 * push[0], -0.001 * push[1])
            if edge and turn % 8 == 5:
                did = 0.0, 0.0
            hand.learn([(did[0] - before[0], did[1] - before[1])])
            before = did
            hand.sent.append((dice.uniform(-40, 40), dice.uniform(-40, 40)))
        return hand

    free, edged = pushed(False), pushed(True)
    assert free.known and edged.known and free.late == edged.late == 2
    assert edged.does((40.0, 0.0))[0] == pytest.approx(free.does((40.0, 0.0))[0], rel=0.25)
