"""What one knows of oneself: which part of the mind has been right, and where.

Each part of a mind says what it expects and how clearly it does. Later it is seen whether it came
so. How often a part was right where it spoke as clearly as now is how far it may be relied on now;
no part is trusted by its name. A record of long ago weighs less than one of yesterday, since the
part itself has learned meanwhile.
"""

from __future__ import annotations

import math
from collections.abc import Hashable

_FADES = 0.995   # what is left of a record when another one is added
_STEPS = 12      # so many shades of how clearly a part may speak


class Myself:
    def __init__(self) -> None:
        # (which part, how clearly it spoke) -> [came so, did not]
        self.record: dict[tuple[str, int], list[float]] = {}

    @staticmethod
    def shade(clearly: float) -> int:
        """How clearly, by halves: 0.4 and 0.8 are as far from one another as 0.1 and 0.2."""
        return min(_STEPS, max(0, _STEPS + math.floor(math.log2(clearly)))) if clearly > 0 else 0

    def relies(self, part: str, clearly: float) -> float:
        """The chance that it comes so, no greater than the record allows to say."""
        right, wrong = self.record.get((part, self.shade(clearly)), (0.0, 0.0))
        seen = right + wrong
        if not seen:
            return 0.0
        # the lower end of what the true share may be (Wilson 1927), one error down
        share = right / seen
        return (share + 0.5 / seen - math.sqrt(
            share * (1 - share) / seen + 0.25 / seen ** 2)) / (1 + 1 / seen)

    def saw(self, part: str, clearly: float, came_so: bool) -> None:
        kept = self.record.setdefault((part, self.shade(clearly)), [0.0, 0.0])
        kept[0] = kept[0] * _FADES + came_so
        kept[1] = kept[1] * _FADES + (not came_so)

    def told(self) -> list:
        return [[part, shade, *kept] for (part, shade), kept in sorted(self.record.items())]

    @classmethod
    def of(cls, told: list) -> Myself:
        one = cls()
        one.record = {(part, shade): [right, wrong] for part, shade, right, wrong in told}
        return one


def clearest(says: dict[Hashable, float]) -> tuple[Hashable, float] | None:
    """What a part holds for best, and by how much more than for the next one."""
    if len(says) < 2:
        return None
    first, second = sorted(says, key=says.get, reverse=True)[:2]
    return first, says[first] - says[second]
