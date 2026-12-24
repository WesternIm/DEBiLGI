"""What brings what about, told from what only comes along with it.

Two things may come together because one brings the other, or because a third brings both.  Watching
does not tell these apart: the rooster and the sunrise come together every day.  Doing does.  So
what comes along with what is only a hunch here, of where to look; and a cause is what it has tried:
the other thing came oftener where the bot brought this one about itself.

Given: that it can bring a thing about or hold it still, and sees what came of it.
Learned: which things bring which, and whether straight or through another.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

SURE = 0.99     # so sure it has to be, over all the pairs it looks at
MATTERS = 0.15  # a thing that comes oftener by less than this is not held to be brought about

Deed = tuple[int | None, int | None]  # what it brings about, what it holds still


def _surer(yes: float, of: float, base_yes: float, base_of: float, by: float = 0.0) -> float:
    """How likely the first comes oftener than the second, by more than ``by``."""
    a, b = (yes + 1) / (of + 2), (base_yes + 1) / (base_of + 2)
    spread = math.sqrt(a * (1 - a) / (of + 3) + b * (1 - b) / (base_of + 3))
    return 0.5 * (1 + math.erf((a - b - by) / (spread * math.sqrt(2))))


@dataclass(slots=True)
class Causes:
    things: int
    came: dict[Deed, list[float]] = field(default_factory=dict)  # deed → how often each came
    times: dict[Deed, int] = field(default_factory=lambda: defaultdict(int))
    along: dict[tuple[int, int], int] = field(default_factory=lambda: defaultdict(int))

    def saw(self, deed: Deed, came: Collection[int]) -> None:
        """One go: what it did (``(None, None)``: it only watched), and what came, in its order."""
        if deed == (None, None):
            for n, first in enumerate(came):
                for then in tuple(came)[n + 1:]:
                    self.along[first, then] += 1
        seen = self.came.setdefault(deed, [0.0] * self.things)
        for thing in came:
            seen[thing] += 1
        self.times[deed] += 1

    def _of(self, deed: Deed, thing: int) -> tuple[float, int]:
        return (self.came[deed][thing], self.times[deed]) if deed in self.came else (0.0, 0)

    def _brings(self, one: int, other: int) -> float:
        """How likely ``other`` comes oftener where ``one`` was brought about."""
        return _surer(*self._of((one, None), other), *self._of((None, None), other))

    def _does_not(self, one: int, other: int) -> float:
        """How likely it comes no oftener, or by too little to matter."""
        return 1 - _surer(*self._of((one, None), other), *self._of((None, None), other), MATTERS)

    def hunch(self, one: int, other: int) -> float:
        """How likely ``other`` comes along after ``one`` oftener than without it, by what it saw
        while it did nothing."""
        all_goes = self.times.get((None, None), 0)
        ones, others = (self._of((None, None), t)[0] for t in (one, other))
        after, before = self.along.get((one, other), 0), self.along.get((other, one), 0)
        return _surer(after, ones, others - after - before, all_goes - ones) if (
            all_goes) else 0.5

    @property
    def _enough(self) -> float:
        return 1 - (1 - SURE) / max(1, self.things * (self.things - 1))

    def brings(self) -> set[tuple[int, int]]:
        """(cause, what it brings about), straight or through others."""
        return {(a, b) for a in range(self.things) for b in range(self.things)
                if a != b and self._brings(a, b) >= self._enough}

    def _still(self, one: int, other: int, through: int) -> tuple[float, float]:
        """With ``through`` held still: how likely ``one`` still brings ``other``; that it does
        not."""
        done = self._of((one, through), other)
        base = self._of((None, through), other)
        return _surer(*done, *base), 1 - _surer(*done, *base, MATTERS)

    def _ways(self, brings: Iterable[tuple[int, int]]) -> list[tuple[int, int, int]]:
        brings = set(brings)
        return [(a, b, c) for a, b in sorted(brings) for c in range(self.things)
                if (a, c) in brings and (c, b) in brings and c not in (a, b)]

    def straight(self) -> set[tuple[int, int]]:
        """Those that bring it about by themselves, and not only through another."""
        brings = self.brings()
        return brings - {(a, b) for a, b, c in self._ways(brings)
                         if self._still(a, b, c)[1] >= SURE}

    def to_get(self, thing: int, barred: Collection[int] = ()) -> int | None:
        """What to bring about so that ``thing`` comes, not doing it itself: a cause it has tried,
        or else what came along with it; ``None``: it has not even a hunch."""
        others = [a for a in range(self.things) if a != thing and a not in barred]
        if able := [a for a in others if (a, thing) in self.brings()]:
            return max(able, key=lambda a: self._of((a, None), thing)[0] / self.times[a, None])
        likely = [a for a in others if self.hunch(a, thing) >= 0.9 > self._does_not(a, thing)]
        return max(likely, default=None, key=lambda a: self.hunch(
            a, thing) * self._brings(a, thing))

    def wish(self, dice: random.Random) -> Deed | None:
        """The deed whose outcome is least known; ``None``: nothing is left to find out."""
        need: dict[Deed, float] = defaultdict(float)
        for a in range(self.things):
            for b in range(self.things):
                if a == b:
                    continue
                if max(may := self._brings(a, b), self._does_not(a, b)) < self._enough:
                    # (what looks likelier to be so is looked into first)
                    self._ask(need, (a, None), (None, None), may * self.hunch(a, b))
        if not need:
            for a, b, c in self._ways(self.brings()):
                known = max(self._still(a, b, c))
                if known < SURE:
                    self._ask(need, (a, c), (None, c), 1 - known)
        if not need:
            return None
        most = max(need.values())
        return dice.choice([deed for deed, much in need.items() if much >= most - 1e-12])

    def _ask(self, need: dict[Deed, float], doing: Deed, base: Deed, much: float) -> None:
        """What is not known is asked of the one of the two counts that knows less."""
        times, other = self.times.get(doing, 0), self.times.get(base, 0)
        need[doing if times <= other else base] += much
