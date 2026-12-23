"""A training ground for carrying: take a thing, bring it to its place, let it go.

What the button does is the game's secret (held down, or one click to take and one to put), and so
is which place is right for which thing.  Only the end is felt as good or bad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from debilgi.games.drive import Drive
from debilgi.play.reflex import Felt
from debilgi.play.sight import Seen

RED, BLUE = (0.9, 0.2, 0.2), (0.2, 0.3, 0.9)
HOLE, NEST, STONE = (0.05, 0.05, 0.05), (0.9, 0.8, 0.1), (0.55, 0.55, 0.55)


@dataclass
class Carry(Drive):
    pairs: tuple = ((RED, HOLE),)  # which thing belongs where
    stones: int = 1  # what is only in the way
    click: bool = False  # one click takes, another puts
    slip: float = 0.0  # the chance in a moment that it slips from the hand
    stay: int = 900
    size: float = 60.0
    wide: float = 100.0  # how large a place is
    right: list = field(default_factory=list)  # of each trial: was it brought where it belongs

    def _rest(self) -> None:
        self.on, self.start = None, self.now + self.dice.randint(5, 20)
        self.down, self.held, self.still = getattr(self, "down", False), None, []

    def _begin(self) -> None:
        w, h = self.window
        spots: list[tuple[float, float]] = []
        while len(spots) < len(self.pairs) + self.stones + 1:
            spot = self.dice.uniform(80, w - 80), self.dice.uniform(80, h - 80)
            if all(math.dist(spot, s) > 1.7 * self.wide for s in spots):
                spots.append(spot)
        self.on, (self.what, self.goal) = self.now, self.dice.choice(self.pairs)
        self.at = list(spots.pop())
        self.still = [(s, look) for s, (_, look) in zip(spots, self.pairs, strict=False)]
        self.still += [(s, STONE) for s in spots[len(self.pairs):]]

    def _end(self, right: bool) -> None:
        self.right.append(right)
        self.log.append(self.now - self.on)
        self._rest()

    def moment(self):
        was = tuple(self.pointer)
        self._carry()
        self.now += 1
        if self.held:
            self.at = [min(max(a + p - q, 0), n) for a, p, q, n in zip(
                self.at, self.pointer, was, self.window, strict=True)]
            if self.dice.random() < self.slip:
                self.held = None
        felt = []
        if self.on is None and self.now >= self.start:
            self._begin()
        elif self.on is not None and self.now - self.on >= self.stay:
            self._end(False)
        while self.presses and self.presses[0][0] <= self.now:
            self.presses.pop(0)
            self.down = not self.down
            felt.append(Felt(True, self._button()))
        return self._frame(), (self.pointer[0] / self.window[0],
                               self.pointer[1] / self.window[1]), tuple(felt)

    def _button(self) -> bool | None:
        if self.on is None or self.click and not self.down:
            return None
        if self.held:
            self.held = None
            for spot, look in self.still:
                if look != STONE and max(abs(a - b) for a, b in zip(
                        self.at, spot, strict=True)) <= self.wide / 2:
                    good = look == self.goal
                    self._end(good)
                    return good
        elif self.down and max(abs(a - b) for a, b in zip(
                self.at, self.pointer, strict=True)) <= self.size / 2:
            self.held = True
        return None

    def _frame(self) -> tuple[Seen, ...]:
        w, h = self.window
        drawn = [(s, look, self.wide) for s, look in self.still]
        if self.on is not None:
            drawn.append((self.at, self.what, self.size))
        self.dice.shuffle(drawn)
        return tuple(Seen((x + self.dice.gauss(0, self.shake)) / w,
                          (y + self.dice.gauss(0, self.shake)) / h,
                          tuple(v + self.dice.gauss(0, 0.01) for v in look), (z / w, z / h))
                     for (x, y), look, z in drawn)


def carried(player, game: Carry, trials: int, dice=None) -> list[bool]:
    """So many trials more: of each, whether the thing was brought where it belongs."""
    before = len(game.right)
    while len(game.right) - before < trials:
        game.push(*player.moment(*game.moment(), dice))
    return game.right[before:]
