"""A room of things that set one another off, and nobody tells which.

Some things come about by themselves now and then, some are set off by others, not every time, and
some two by one third, so that they come together and neither brings the other. The player may set
one thing off, or hold one still, or only watch; then sees which came, in the order they came in.
"""

from __future__ import annotations

import random

from debilgi.play.causes import Deed


class Room:
    def __init__(self, luck: random.Random, things: int = 5) -> None:
        self.order = luck.sample(range(things), things)
        self._alone = [luck.uniform(0.05, 0.3) for _ in range(things)]
        self.by = {(a, b): luck.uniform(0.7, 0.95) for n, b in enumerate(self.order)
                   for a in self.order[:n] if luck.random() < 0.35}

    def go(self, deed: Deed, luck: random.Random) -> list[int]:
        came: list[int] = []
        for thing in self.order:
            if thing != deed[1] and (
                    thing == deed[0] or luck.random() < self._alone[thing] or any(
                    luck.random() < self.by.get((a, thing), 0.0) for a in came)):
                came.append(thing)
        return came

    def brings(self) -> set[tuple[int, int]]:
        """Straight or through others: for the one who checks the player, not for the player."""
        found = set(self.by)
        while more := {(a, d) for a, b in found for c, d in found if b == c} - found:
            found |= more
        return found
