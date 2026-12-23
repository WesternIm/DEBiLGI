"""Acting in time: what to press, when, and where it will be by then, learned by own tries alone."""

from __future__ import annotations

import random

import pytest

from debilgi.games.range import Range, played
from debilgi.play.reflex import Body, Lead, Reflex

RED, GREEN, BLUE = (0.9, 0.1, 0.1), (0.1, 0.9, 0.2), (0.1, 0.2, 0.9)


def _lived(trials: int, mind: Reflex | None = None, seed: int = 1, **setting):
    mind, game = mind or Reflex(), Range(seed=seed, **setting)
    mind.begin()
    return mind, played(mind, game, trials, random.Random(seed)), game


def _right(log) -> float:
    return sum(right for _, right, _ in log) / len(log)


def test_a_light_is_pressed_as_soon_as_a_press_can_land() -> None:
    mind, _, _ = _lived(40)
    assert mind.body.delay == 5  # its own delay, found out
    _, log, game = _lived(60, mind, seed=2)
    assert _right(log) == 1 and game.false <= 3
    assert max(moments for *_, moments in log) <= 5 + 2


def test_it_finds_out_what_is_to_be_left_alone() -> None:
    choice = {"good": (GREEN,), "bad": (RED,), "stay": 14}
    mind, _, _ = _lived(100, **choice)
    _, log, _ = _lived(60, mind, seed=2, **choice)
    assert _right(log) >= 0.95


def test_what_was_good_is_bad_now_and_it_learns_anew() -> None:
    choice = {"stay": 14}
    mind, _, _ = _lived(120, good=(GREEN,), bad=(RED,), **choice)
    _, log, _ = _lived(160, mind, seed=2, good=(RED,), bad=(GREEN,), **choice)
    assert _right(log[:10]) < 0.7
    assert _right(log[-60:]) >= 0.9


@pytest.mark.parametrize("other", [
    {"window": (1920, 1080)}, {"window": (500, 400)}, {"speed": 16.0}, {"path": "arc"},
    {"path": "wave"}, {"lag": 8}])
def test_a_moving_target_is_led_in_settings_it_never_met(other, tmp_path) -> None:
    mind, _, _ = _lived(100, kind="fly")
    mind.save(tmp_path / "mind.json")
    _, log, _ = _lived(50, Reflex.load(tmp_path / "mind.json"), seed=3, **{"kind": "fly", **other})
    assert _right(log) >= 0.95


def test_without_leading_a_moving_target_is_missed() -> None:
    class Still(Lead):
        def learn(self, path, ahead, size) -> None:
            pass

    mind = Reflex(lead=Still())
    _lived(100, mind, kind="fly")
    _, log, _ = _lived(50, mind, seed=2, kind="fly")
    assert _right(log) < 0.5


def test_where_it_cannot_be_in_time_it_is_not_sure() -> None:
    mind, _, _ = _lived(60, stay=20)
    game, dice, sure = Range(seed=4, stay=3), random.Random(4), []
    mind.begin()
    while len(game.log) < 60:
        if (order := mind.moment(*game.moment(), dice)) is not None:
            sure.append(mind.orders[-1].sure)
            game.press(*order)
    assert sum(sure[-20:]) / 20 < 0.5


def test_a_nearer_press_is_never_held_worse() -> None:
    body = Body()
    dice = random.Random(3)
    for _ in range(200):
        off = dice.uniform(0, 2)
        body.learn(off, off < 0.5, 1.0)
    chances = [body.reach(off / 10) for off in range(20)]
    assert chances == sorted(chances, reverse=True)
    assert chances[0] > 0.9 > 0.1 > chances[-1]
