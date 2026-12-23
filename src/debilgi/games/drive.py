"""A training ground for the hand: the same lights and targets, with a pointer that has to be
driven there.  What a push does is the game's secret: how far, which way, how late, and whether the
pointer goes over a still window or the view turns around it."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from debilgi.games.range import Range


@dataclass
class Drive(Range):
    gain: float = 1.0  # points for one push
    turned: float = 0.0  # degrees the mouse is held askew
    upside: bool = False  # up is down
    quicker: float = 0.0  # so much further goes the largest push for its size
    camera: bool = False
    cap: float = 40.0
    stay: int = 90

    def __post_init__(self) -> None:
        super().__post_init__()
        self.pointer = [self.window[0] / 2, self.window[1] / 2]
        self.view = [0.0, 0.0]
        self.pushes: list[tuple[int, float, float]] = []

    def push(self, x: float, y: float, press: bool) -> None:
        long = math.hypot(x, y)
        if long > self.cap:
            x, y = x * self.cap / long, y * self.cap / long
        self.pushes.append((self.now + self.lag, x, y))
        if press:
            self.presses.append((self.now + self.lag, None, None))

    def least(self) -> float:
        """The fewest moments a pointer can take to the thing that has just come up."""
        far = math.dist(self.at, self.pointer)
        return max(0.0, far - self.size / 2) / (self.gain * self.cap * (1 + self.quicker)) + (
            self.lag)

    def _carry(self) -> None:
        while self.pushes and self.pushes[0][0] <= self.now + 1:
            _, x, y = self.pushes.pop(0)
            by = self.gain * (1 + self.quicker * math.hypot(x, y) / self.cap)
            a = math.radians(self.turned)
            x, y = by * (x * math.cos(a) - y * math.sin(a)), by * (
                x * math.sin(a) + y * math.cos(a))
            y = -y if self.upside else y
            if self.camera:
                self.view = [self.view[0] + x, self.view[1] + y]
            else:
                self.pointer = [min(max(self.pointer[0] + x, 0), self.window[0]),
                                min(max(self.pointer[1] + y, 0), self.window[1])]

    def moment(self):
        """What is seen, where the pointer is, what is felt."""
        self._carry()
        (w, h), was = self.window, self.on
        aim = (self.pointer[0] + self.view[0]) / w, (self.pointer[1] + self.view[1]) / h
        self.presses = [(due, *(v if v is not None else aim[i] * (w, h)[i]
                                for i, v in enumerate(at))) if due <= self.now + 1 else (due, *at)
                        for due, *at in self.presses]
        frame, felt = super().moment()
        if self.on is not None and self.on != was:
            self.pointer, kept = [self.pointer[0] + self.view[0],
                                  self.pointer[1] + self.view[1]], self.pointer
            self.best = self.least()
            self.pointer = kept
        frame = tuple(replace(s, x=s.x - self.view[0] / w, y=s.y - self.view[1] / h)
                      for s in frame)
        return frame, (self.pointer[0] / w, self.pointer[1] / h), felt


def driven(player, game: Drive, trials: int, dice: random.Random | None = None) -> list:
    """So many trials more; of each (good?, outcome, moments to landing, the fewest possible)."""
    out, before = [], len(game.log)
    while len(game.log) - before < trials:
        had = len(game.log)
        frame, pointer, felt = game.moment()
        if len(game.log) > had:
            out.append((*game.log[-1], game.best))
        game.push(*player.moment(frame, pointer, felt, dice))
    return out
