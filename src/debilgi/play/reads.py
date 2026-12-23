"""Reads how another player chooses where all choose at once.

Several guesses are held at a time, each hanging the choice on one part of what that player sees (or
on nothing): «with this there, they take that, whenever it is to be had»; or that they go anyhow.
Each says beforehand how likely every choice is, and is believed as far as what it said came true;
one more guess is that they go as the mind itself would. What came true long ago counts for less,
since people change; and for the same reason every habit is guessed at twice, by all that was seen
of them and by the last of it only.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

_FADES = 0.97     # how much of what a guess earned is left after each choice
_OF_LATE = 0.94   # and how much of what they chose, where only the last of it is gone by
_SLOW = 60.0      # after so many choices a habit may be believed by half at most
_UNKNOWN = 1.0    # what was never offered is taken as readily as anything, so many times over
_PLAINLY = "as I would"
_ANYHOW = "anyhow"
_BELIEVED = "believed"


class Reads:
    """What is made of one player."""

    def __init__(self) -> None:
        self.told: dict[Hashable, list[float]] = {}   # (guess, part, way) -> taken, due
        self.earned: dict[Hashable, float] = {_PLAINLY: 0.0}
        self.met = 0.0        # how many of their choices were seen
        self.surprise = 0.0   # of the last choice, in bits
        self._made: dict[Hashable, object] = {}   # what was made of it since the last choice seen

    @staticmethod
    def _guesses(seen: Hashable) -> list[tuple[Hashable, Hashable]]:
        parts = list(enumerate(seen)) if isinstance(seen, tuple) else [(0, seen)]
        habits = [("always", None), *parts]
        return [(_ANYHOW, None), *habits, *((("of late", what), part) for what, part in habits)]

    def _by(self, guess: Hashable, part: Hashable, ways: Sequence[Hashable]) -> list[float]:
        if guess == _ANYHOW:
            return [1 / len(ways)] * len(ways)
        out = []
        for way in ways:
            taken, due = self.told.get((guess, part, way), (0.0, 0.0))
            out.append((taken + _UNKNOWN) / (due + _UNKNOWN))
        whole = sum(out)
        return [o / whole for o in out]

    def believed(self) -> dict[Hashable, float]:
        if _BELIEVED in self._made:
            return self._made[_BELIEVED]
        best = max(self.earned.values())
        odds = {guess: math.exp(earned - best) for guess, earned in self.earned.items()}
        # one that is not a habit is thought as likely as all the habits together
        odds[_PLAINLY] *= max(len(odds) - 1, 1)
        whole = sum(odds.values())
        found = self._made[_BELIEVED] = {guess: o / whole for guess, o in odds.items()}
        return found

    def trust(self) -> float:
        """How surely they go by some habit and not as the mind itself would."""
        return (1 - self.believed()[_PLAINLY]) * self.met / (self.met + _SLOW)

    def expects(self, seen: Hashable, ways: Sequence[Hashable]) -> list[float]:
        """How likely each way is if they go by habit."""
        key = (seen, *ways)
        if key not in self._made:
            self._made[key] = self._expects(seen, ways)
        return self._made[key]

    def _expects(self, seen: Hashable, ways: Sequence[Hashable]) -> list[float]:
        believed, out, heard = self.believed(), [0.0] * len(ways), 0.0
        for guess, part in self._guesses(seen):
            share = believed.get(guess, 0.0)
            if share >= 0.01:
                heard += share
                for at, odds in enumerate(self._by(guess, part, ways)):
                    out[at] += share * odds
        return [o / heard for o in out] if heard else [1 / len(ways)] * len(ways)

    def watch(self, seen: Hashable, ways: Sequence[Hashable], way: Hashable,
              as_i_would: Sequence[float]) -> None:
        """What they chose of what they had."""
        at = list(ways).index(way)
        if len(ways) < 2:
            return
        habit, trust = self.expects(seen, ways), self.trust()
        self._made = {}
        self.met += 1
        said = trust * habit[at] + (1 - trust) * as_i_would[at]
        self.surprise = -math.log2(max(said, 1e-6))
        self.earned = {guess: earned * _FADES for guess, earned in self.earned.items()}
        self.earned[_PLAINLY] += math.log(max(as_i_would[at], 1e-6))
        for guess, part in self._guesses(seen):
            odds = self._by(guess, part, ways)
            self.earned.setdefault(guess, self.earned[_PLAINLY] - math.log(
                max(as_i_would[at], 1e-6)))
            self.earned[guess] += math.log(odds[at])
            keeps = _OF_LATE if isinstance(guess, tuple) else 1.0
            for one in ways:
                got = self.told.setdefault((guess, part, one), [0.0, 0.0])
                got[0] = got[0] * keeps + (one == way)
                got[1] = got[1] * keeps + 1 / len(ways)
