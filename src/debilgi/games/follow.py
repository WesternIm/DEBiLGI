"""Following games: cups and a ball, and their kin, for ``debilgi.play``.

The game knows its rules and draws what can be seen; the player gets only that.  Sizes are in points
of a window, what is seen is told in shares of it, shuffled each moment and with no names.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field

from debilgi.play.sight import Seen

CUP = (0.8, 0.3)
BALL = (0.2, 0.9)
BRIGHT = (0.8, 0.9)
CLOTH = (1.6, 0.1)


@dataclass
class Round:
    """One round.  ``kind``: ``cups`` (the ball rides under its cup), ``pit`` (it lies in a hollow
    and stays, only the cups go round), ``blink`` (nothing is hidden, one of many alike blinks)."""

    seed: int = 0
    kind: str = "cups"
    cups: int = 3
    swaps: int = 5
    pace: int = 14  # moments one swap takes; less is quicker
    path: str = "arc"  # arc, line or ring (three at once)
    overlap: float = 0.0  # how much of a swap goes on while the next begins
    window: tuple[int, int] = (800, 600)
    shake: float = 1.0  # points of tremble
    stolen: bool = False
    cloth: bool = False
    rehide: bool = False
    look_cup: tuple[float, float] = CUP
    places: list[tuple[float, float]] = field(default_factory=list)
    ball: int = 0
    target: tuple[float, float] | None = None
    truth: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.dice = random.Random(self.seed)
        w, h = self.window
        self.size = min(w / (self.cups + 1) * 0.6, h * 0.18)
        self.places = [(w * (i + 1) / (self.cups + 1), h * 0.6) for i in range(self.cups)]
        self.ball = self.dice.randrange(self.cups)

    # -- what can be seen -----------------------------------------------------------------------
    def _frame(self, cups: list[tuple[float, float]], ball: tuple[float, float] | None,
               bright: int | None = None) -> tuple[Seen, ...]:
        w, h = self.window
        drawn = []
        for i, (x, y) in enumerate(cups):
            # one that stands behind another, nearly all of it covered, is not seen
            if any(math.hypot(x - a, y - b) < self.size * 0.35 for a, b in cups[i + 1:]):
                continue
            drawn.append((x, y, BRIGHT if i == bright else self.look_cup))
        if ball is not None:
            drawn.append((*ball, BALL))
        self.truth.append((list(cups), ball))
        self.dice.shuffle(drawn)
        return tuple(Seen((x + self.dice.gauss(0, self.shake)) / w,
                          (y + self.dice.gauss(0, self.shake)) / h,
                          tuple(v + self.dice.gauss(0, 0.01) for v in look))
                     for x, y, look in drawn)

    def show(self) -> Iterator[tuple[Seen, ...]]:
        """The round up to the question, moment by moment."""
        cups = list(self.places)
        hidden = self.kind != "blink"
        pit = cups[self.ball]
        if hidden:
            yield from self._cover(cups, self.ball)
        else:
            for t in range(12):
                yield self._frame(cups, None, self.ball if 4 <= t < 9 else None)
        for _ in range(4):
            yield self._frame(cups, None)
        for n in range(1 if self.cloth else self.swaps):
            if self.cloth:
                self.dice.shuffle(cups)
                for _ in range(20):
                    w, h = self.window
                    yield (Seen(0.5, 0.6, CLOTH),)
                yield self._frame(cups, None)
            else:
                yield from self._swap(cups)
            if self.rehide and n == self.swaps // 2:
                other = self.dice.choice([i for i in range(self.cups) if i != self.ball])
                yield from self._carry(cups, self.ball, other)
                self.ball = other
        for _ in range(3):
            yield self._frame(cups, None)
        self.cups_now = cups
        self.target = None if self.stolen else pit if self.kind == "pit" else cups[self.ball]

    def _up(self, cups: list, ups: dict[int, float]) -> list[tuple[float, float]]:
        return [(x, y - ups.get(i, 0.0) * self.size * 1.6) for i, (x, y) in enumerate(cups)]

    def _cover(self, cups: list, which: int) -> Iterator[tuple[Seen, ...]]:
        """The ball is shown under its raised cup, then the cup comes down."""
        for up in [1.0] * 6 + [t / 8 for t in range(8, -1, -1)]:
            yield self._frame(self._up(cups, {which: up}), cups[which] if up > 0.2 else None)

    def _carry(self, cups: list, a: int, b: int) -> Iterator[tuple[Seen, ...]]:
        """In plain sight the ball goes from under one cup to under another."""
        rise = [t / 8 for t in range(1, 9)]
        for up in rise:
            yield self._frame(self._up(cups, {a: up, b: up}), cups[a] if up > 0.2 else None)
        (x0, y0), (x1, y1) = cups[a], cups[b]
        for t in range(1, 11):
            s = (1 - math.cos(math.pi * t / 10)) / 2
            yield self._frame(self._up(cups, {a: 1.0, b: 1.0}), (
                x0 + (x1 - x0) * s, y0 + (y1 - y0) * s + math.sin(math.pi * s) * self.size * 1.2))
        for up in rise[-2::-1] + [0.0]:
            yield self._frame(self._up(cups, {a: up, b: up}), cups[b] if up > 0.2 else None)

    def _swap(self, cups: list) -> Iterator[tuple[Seen, ...]]:
        count = 3 if self.path == "ring" and self.cups > 2 else 2
        who = self.dice.sample(range(self.cups), count)
        start = [cups[i] for i in who]
        goal = start[1:] + start[:1]
        bend = self.dice.choice((-1, 1))
        pace = max(4, round(self.pace * self.dice.uniform(0.8, 1.2)))
        for t in range(1, pace + 1):
            s = (1 - math.cos(math.pi * t / pace)) / 2
            for k, i in enumerate(who):
                (x0, y0), (x1, y1) = start[k], goal[k]
                side = 0.0 if self.path == "line" else bend * (1 if x1 > x0 else -1)
                lift = side * math.sin(math.pi * s) * self.size * (0.9 if count == 2 else 1.3)
                cups[i] = (x0 + (x1 - x0) * s, y0 + (y1 - y0) * s + lift)
            yield self._frame(cups, None)

    # -- the answer -----------------------------------------------------------------------------
    def answer(self, x: float, y: float) -> tuple[bool, tuple[tuple[Seen, ...], ...]]:
        """Plus or minus for the place shown, and what is seen when everything is opened."""
        w, h = self.window
        right = self.target is not None and math.hypot(
            x * w - self.target[0], y * h - self.target[1]) < self.size * 0.6
        open_cups = [(a, b - self.size * 1.6) for a, b in self.cups_now]
        ball = self.target if self.kind != "blink" else None
        return right, tuple(self._frame(
            open_cups if self.kind != "blink" else self.cups_now, ball) for _ in range(3))
