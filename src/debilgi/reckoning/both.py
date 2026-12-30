"""Where several lines of signs are true at once («4x + 2y = 4; x + 3y = -4»), for several letters.

No way of solving is written here for any kind of line. It is tried from many places: as each letter
is moved a little, it is seen how much the sides come nearer, and all are moved to where they would
meet; where they do meet is a place that is kept. Places without end, as with sin, are not told.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from debilgi.reckoning.shares import NotKnown

_WRONG = (ValueError, ZeroDivisionError, OverflowError, TypeError)
_FROM = {2: (0.37, -0.61, 1.3, -2.2, 4.7, -7.9, 17.3, -31.7, 91.0), 3: (0.37, -1.6, 3.9, -8.3, 23.0)}
_STEPS, _MOST = 40, 6
Off = Callable[[Sequence[float]], float]


@dataclass(frozen=True)
class Places:
    letters: tuple[str, ...]
    at: tuple[tuple[float, ...], ...]


def times_between(text: str, letters: Sequence[str], names: Sequence[str]) -> str:
    """«xy», «x(y + 1)»: a letter by a letter or a bracket is as many times it."""
    text = re.sub(r"(?<![^\W\d_])[^\W\d_]{2,}(?![^\W\d_])", lambda m: m[0] if m[
        0] in names or not {*m[0]} <= {*letters} else "*".join(m[0]), text)
    one = "".join(map(re.escape, letters))
    return re.sub(rf"(?<=\d)\s*(?=\()|(?<=\))\s*(?=\(|[{one}](?![^\W\d_]))|(?<=(?<![^\W\d_])[{one}])\s*(?=\()",
                  "*", text)


def _all_off(offs: Sequence[Off], at: Sequence[float]) -> list[float] | None:
    try:
        much = [off(at) for off in offs]
    except _WRONG:
        return None
    return None if any(isinstance(m, complex) or not math.isfinite(m) for m in much) else much


def _small(sides: Sequence[Sequence[float]], at: Sequence[float]) -> float:
    """How far off the sides may be and still meet: where the numbers are great, so is what the
    machine loses."""
    return 1e-9 * max(1.0, *(sum(abs(s[k] * x) for s, x in zip(sides, at, strict=True)) / 1e3
                             for k in range(len(at))))


def _solved(rows: list[list[float]]) -> list[float] | None:
    """How far to move each letter, for every side to meet the other if they go on as they do."""
    n = len(rows)
    for i in range(n):
        best = max(range(i, n), key=lambda k: abs(rows[k][i]))
        if abs(rows[best][i]) < 1e-13:
            return None
        rows[i], rows[best] = rows[best], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i:
                rows[k] = [v - rows[k][i] * w for v, w in zip(rows[k], rows[i], strict=True)]
    return [row[-1] for row in rows]


def _from(offs: Sequence[Off], at: list[float]) -> list[float] | None:
    much, small = _all_off(offs, at), 1e-9
    for _ in range(_STEPS):
        if much is None:
            return None
        far = max(map(abs, much))
        sides = []
        for i, x in enumerate(at):
            h = 1e-6 * max(1.0, abs(x))
            up = _all_off(offs, [*at[:i], x + h, *at[i + 1:]])
            down = _all_off(offs, [*at[:i], x - h, *at[i + 1:]])
            if up is None or down is None:
                return at if far < small else None
            sides.append([(u - d) / (2 * h) for u, d in zip(up, down, strict=True)])
        small = _small(sides, at)
        move = _solved([[*(s[k] for s in sides), -much[k]] for k in range(len(offs))])
        if move is None:
            return at if far < small else None
        part = 1.0
        while part > 0.03:
            to = [x + part * m for x, m in zip(at, move, strict=True)]
            there = _all_off(offs, to)
            if there is not None and max(map(abs, there)) < far:
                break
            part /= 2
        else:
            return at if far < small else None
        if max(map(abs, to)) > 1e7:
            return None
        near = max(abs(a - b) for a, b in zip(at, to, strict=True))
        at, much = to, there
        if near < 1e-13 * max(1.0, *map(abs, at)):
            break
    return at if much is not None and max(map(abs, much)) < small else None


def found(offs: Sequence[Off], letters: tuple[str, ...],
          exact: Callable[[float], float]) -> Places:
    """``exact``: the plain number near by."""
    if len(offs) != len(letters) or len(letters) not in _FROM:
        raise NotKnown("as many lines as letters")
    kept: list[tuple[float, ...]] = []
    near = _FROM[len(letters)]
    starts = itertools.product(near, repeat=len(letters))
    if len(letters) == 2:  # (the numbers may be great, or very small)
        starts = itertools.chain(starts, *(itertools.product(
            [x * by for x in near[:6]], repeat=2) for by in (300.0, 0.01)))
    for start in starts:
        if (at := _from(offs, list(start))) is None:
            continue
        plain = tuple(map(exact, at))
        much, was = _all_off(offs, plain), _all_off(offs, at)
        at = plain if much is not None and max(map(abs, much)) <= max(
            1e-9, 2 * max(map(abs, was or [0.0]))) else tuple(at)
        if not any(max(abs(a - b) for a, b in zip(at, one, strict=True)) < 1e-5 * max(
                1.0, *map(abs, at)) for one in kept):
            kept.append(at)
        if len(kept) > _MOST:
            raise NotKnown("places without end")
    if not kept:
        raise NotKnown("no place was met")  # (which is not that there is none)
    return Places(letters, tuple(sorted(kept)))


__all__ = ["Places", "found", "times_between"]
