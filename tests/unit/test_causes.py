"""What brings what about is learned by doing; what only comes along is not held for a cause."""

from __future__ import annotations

import random

from debilgi.play.causes import Causes


def _learn(go, things: int, seed: int = 5, goes: int = 1500) -> Causes:
    luck, mind = random.Random(seed), Causes(things)
    for _ in range(goes):
        if (deed := mind.wish(luck)) is None:
            break
        mind.saw(deed, go(deed, luck))
    return mind


def test_two_brought_about_by_a_third_do_not_bring_each_other():
    def go(deed, luck):  # 0 brings 1 and then 2
        zero = deed[1] != 0 and (deed[0] == 0 or luck.random() < 0.3)
        return [n for n, so in enumerate((
            zero, deed[1] != 1 and (deed[0] == 1 or zero and luck.random() < 0.9),
            deed[1] != 2 and (deed[0] == 2 or zero and luck.random() < 0.9))) if so]

    assert _learn(go, 3).brings() == {(0, 1), (0, 2)}


def test_through_another_is_not_straight():
    def go(deed, luck):  # 0 brings 1, and 1 brings 2
        came = []
        for thing in range(3):
            if deed[1] != thing and (deed[0] == thing or luck.random() < (
                    0.9 if thing - 1 in came else 0.1)):
                came.append(thing)
        return came

    mind = _learn(go, 3, goes=4000)
    assert mind.brings() == {(0, 1), (1, 2), (0, 2)}
    assert mind.straight() == {(0, 1), (1, 2)}


def test_where_nothing_brings_anything_it_says_so_and_stops():
    mind = _learn(lambda deed, luck: [t for t in range(3) if t != deed[1] and (
        t == deed[0] or luck.random() < 0.2)], 3, goes=5000)
    assert mind.brings() == set()
    assert mind.wish(random.Random(1)) is None
