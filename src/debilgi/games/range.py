"""A training ground for quickness: lights, choices and moving targets, for ``debilgi.play``.

The game knows which looks are good; the player only sees things and feels plus or minus.  A press
takes ``lag`` moments to land.  Sizes are in points of a window, what is seen is in shares of it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from debilgi.play.reflex import Felt
from debilgi.play.sight import Seen

DULL = (0.35, 0.35, 0.35)


@dataclass
class Range:
    """``kind``: ``light`` (one of the buttons lights up), ``pop`` (a target comes up anywhere),
    ``fly`` (a target crosses the window)."""

    seed: int = 0
    kind: str = "light"
    good: tuple = ((0.1, 0.9, 0.2),)
    bad: tuple = ()
    buttons: int = 3
    lag: int = 5
    jitter: int = 0
    stay: int = 30  # moments a light stays on
    ramp: int = 0  # moments it takes to light up
    speed: float = 8.0  # points in a moment
    path: str = "line"  # line, arc (thrown, it falls), wave
    size: float = 60.0
    window: tuple[int, int] = (800, 600)
    shake: float = 1.0
    log: list = field(default_factory=list)  # per trial: (good?, outcome, moments to landing)

    def __post_init__(self) -> None:
        self.dice = random.Random(self.seed)
        w, h = self.window
        row = math.ceil(math.sqrt(self.buttons))
        self.pads = [(w * (i % row + 1) / (row + 1), h * (i // row + 1) / (row + 1))
                     for i in range(self.buttons)] if self.kind == "light" else []
        self.now, self.presses, self.false = 0, [], 0
        self._rest()

    def _rest(self) -> None:
        self.on, self.start = None, self.now + self.dice.randint(8, 40)

    def _begin(self) -> None:
        w, h = self.window
        self.is_good = not self.bad or self.dice.random() < 0.6
        self.look = self.dice.choice(self.good if self.is_good else self.bad)
        self.on = self.now
        if self.kind == "light":
            self.at = self.dice.choice(self.pads)
        elif self.kind == "pop":
            self.at = (self.dice.uniform(self.size, w - self.size),
                       self.dice.uniform(self.size, h - self.size))
        else:
            self.side = self.dice.choice((-1, 1))
            self.pace = self.speed * self.dice.uniform(0.7, 1.3)
            self.high = self.dice.uniform(0.3, 0.7) * h
            self.climb = self.dice.uniform(-0.3, 0.3) * self.pace
            self._move()

    def _move(self) -> None:
        w, h = self.window
        t = self.now - self.on
        x = t * self.pace if self.side > 0 else w - t * self.pace
        whole = w / self.pace
        bend = {"line": self.climb * t, "arc": -h * 1.2 * (t / whole) * (1 - t / whole),
                "wave": h * 0.15 * math.sin(t / 7)}[self.path]
        self.at = (x, self.high + bend + (h * 0.15 if self.path == "arc" else 0))

    def _over(self) -> bool:
        if self.kind == "fly":
            x, y = self.at
            return not (0 <= x <= self.window[0] and 0 <= y <= self.window[1])
        return self.now - self.on >= self.stay

    def press(self, x: float, y: float) -> None:
        late = max(1, self.lag + self.dice.randint(-self.jitter, self.jitter))
        due = max([self.now + late] + [d for d, _, _ in self.presses])
        self.presses.append((due, x * self.window[0], y * self.window[1]))

    def moment(self) -> tuple[tuple[Seen, ...], tuple[Felt, ...]]:
        """One moment of the game: what is seen, what is felt."""
        self.now += 1
        felt = []
        if self.on is None and self.now >= self.start:
            self._begin()
        elif self.on is not None and self.kind == "fly":
            self._move()
        while self.presses and self.presses[0][0] <= self.now:
            _, x, y = self.presses.pop(0)
            hit = self.on is not None and max(
                abs(x - self.at[0]), abs(y - self.at[1])) <= self.size / 2
            felt.append(Felt(True, hit and self.is_good))
            if hit:
                self.log.append((self.is_good, self.is_good, self.now - self.on))
                self._rest()
            else:
                self.false += 1
        if self.on is not None and self._over():
            if self.is_good:
                felt.append(Felt(False, False))
            self.log.append((self.is_good, not self.is_good, None))
            self._rest()
        return self._frame(), tuple(felt)

    def _frame(self) -> tuple[Seen, ...]:
        w, h = self.window
        drawn = [(p, DULL) for p in self.pads if self.on is None or p != self.at]
        if self.on is not None:
            lit = min(1.0, (self.now - self.on + 1) / (self.ramp + 1))
            look = tuple(a + (b - a) * lit for a, b in zip(DULL, self.look, strict=True))
            drawn.append((self.at, look))
        self.dice.shuffle(drawn)
        return tuple(Seen((x + self.dice.gauss(0, self.shake)) / w,
                          (y + self.dice.gauss(0, self.shake)) / h,
                          tuple(v + self.dice.gauss(0, 0.01) for v in look),
                          (self.size / w, self.size / h)) for (x, y), look in drawn)


def played(player, game: Range, trials: int, dice: random.Random | None = None) -> list:
    """So many trials more; gives (good?, outcome, moments to landing) of each."""
    before = len(game.log)
    while len(game.log) - before < trials:
        order = player.moment(*game.moment(), dice)
        if order is not None:
            game.press(*order)
    return game.log[before:]
