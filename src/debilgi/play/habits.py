"""The web of actions: what I see, what I do, what I expect of it.

Kept apart from the web of words and images.  A node says "seeing this, do that"; its two numbers
are how often it came out and how often it did not.  Only here is such a count kept: the bot saw
the outcome itself, while a thing said often is not thereby true.

A new sight borrows from the general node until it has tries of its own.  When the world is found to
have changed its ways, old tries fade, and it is learned anew.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

LENT = 4.0  # how many tries of the general node a new sight borrows
FULL = 40.0  # more tries than this are not remembered one by one


@dataclass(slots=True)
class Habits:
    # (what is seen, what is done) -> [came out, did not]
    nodes: dict[tuple[str, str], list[float]] = field(default_factory=dict)

    def _pair(self, sight: str, kind: str, deed: str) -> tuple[float, float]:
        plus = minus = 0.5
        parts = sight.split("+")
        # from the widest to the narrowest: each lends to the next at most a few of its tries
        for names in (parts if len(parts) > 1 else (), (sight,), (f"{sight} {kind}",)):
            got = [self.nodes.get((name, deed), (0.0, 0.0)) for name in names]
            whole = plus + minus
            lent = min(1.0, (LENT + 1) / whole)
            plus = plus * lent + sum(g[0] for g in got)
            minus = minus * lent + sum(g[1] for g in got)
        return plus, minus

    def hope(self, sight: str, kind: str, deed: str, dice: random.Random | None = None) -> float:
        """The chance that the deed comes out here; with ``dice``, one that leaves room to try."""
        plus, minus = self._pair(sight, kind, deed)
        return dice.betavariate(plus, minus) if dice else plus / (plus + minus)

    def learn(self, sight: str, kind: str, deed: str, good: bool, share: float) -> None:
        """One outcome; ``share`` is how surely it speaks of this deed."""
        if share <= 0.02:
            return
        for name in (sight, f"{sight} {kind}"):
            pair = self.nodes.setdefault((name, deed), [0.0, 0.0])
            keep = min(1.0, FULL / (sum(pair) + 1e-9))
            pair[0] = pair[0] * keep + (share if good else 0.0)
            pair[1] = pair[1] * keep + (0.0 if good else share)

    def fade(self, sight: str, kind: str, by: float) -> None:
        """The world is not as it was: every old try made at this sight counts for less."""
        for (name, _), pair in self.nodes.items():
            if name in (sight, f"{sight} {kind}"):
                pair[:] = [v * (1 - by) for v in pair]

    def to_dict(self) -> list:
        return [[*key, *(round(v, 4) for v in pair)] for key, pair in self.nodes.items()]

    @classmethod
    def from_dict(cls, kept: list) -> Habits:
        return cls({(a, b): [p, m] for a, b, p, m in kept})
