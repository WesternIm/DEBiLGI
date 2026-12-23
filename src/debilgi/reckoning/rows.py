"""A long doing done the short way: «1 + 2 + 3 + … + 100».

To do it step by step takes as many steps as it is long.  Here it is first tried on a few small
ones, done by hand; then a way from what is seen of a row (how many there are, the first, the last)
straight to the whole is looked for; every guess is tried on rows it was not made from, and one
miss throws it out; and what is left is proved, where it can be: right for a row of one, and when
the row grows by one more, it grows by just that much.

Given: the ways of ``heaps``, the numbers one and two, that brackets can be opened, and the wish
for a shorter way.  No row and no formula is told.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction

from debilgi.reckoning.heaps import WAYS, Tree, Way

GUESS = 4  # so many small rows a guess is made from
TRY = 5  # and so many more it is tried on
SIZE = 5  # a longer way than this is not looked for
LONG = 12  # a shorter row is simply done
FAR = 100_000  # a row longer than this is not walked


@dataclass(frozen=True)
class Found:
    """``whole`` of a row, and how it was come by. ``way``: the short way, ``None`` where the row
    was walked; ``proved``: it holds for a row of any length."""

    whole: int
    many: int  # how many there are in the row
    way: Tree | None = None
    given: tuple[tuple[str, int], ...] = ()
    proved: bool = False
    steps: int = 0  # deeds done by hand on the small rows
    thrown: int = 0  # guesses that missed


def _ways_to(names: dict[str, tuple[int, ...]], size: int) -> Iterable[tuple[Tree, tuple]]:
    """Trees over the names, each as often as one likes, the smaller first; of two that do the
    same on all the cases only the first."""
    seen: set[tuple] = set()
    by_size: list[list[tuple[Tree, tuple]]] = [[]]
    first = []
    for name, values in names.items():
        if values not in seen:
            seen.add(values)
            first.append((Tree(name), values))
    by_size.append(first)
    yield from first
    for whole in range(2, size + 1):
        here = []
        for left in range(1, whole):
            for (one, a), (other, b) in itertools.product(by_size[left], by_size[whole - left]):
                for way in WAYS:
                    values = _each(way, a, b)
                    if values is not None and values not in seen:
                        seen.add(values)
                        here.append((Tree(way=way, left=one, right=other), values))
                        yield here[-1]
        by_size.append(here)


def _each(way: Way, one: tuple, other: tuple) -> tuple | None:
    out = []
    for a, b in zip(one, other, strict=True):
        if (value := way(a, b)) is None:
            return None
        out.append(value)
    return tuple(out)


def _own(cases: int, numbers: Iterable[int] = (1, 2)) -> dict[str, tuple[int, ...]]:
    return {str(n): (n,) * cases for n in numbers}


def goes_by(terms: list[int]) -> Callable[[int, int], int | None] | None:
    """How a row goes on, from what is seen of it: (the one before, its place) -> the next. By the
    simplest way there is; where two as simple would part further on, it is not known."""
    if len(terms) < 3:
        return None
    before, after = terms[:-1], tuple(terms[1:])
    names = {"before": tuple(before), "place": tuple(range(2, len(terms) + 1)),
             **_own(len(before)), "gap": (abs(terms[1] - terms[0]),) * len(before)}
    values = {"1": 1, "2": 2, "gap": abs(terms[1] - terms[0])}
    fit = next((t for t, v in _ways_to(names, 3) if v == after), None)
    if fit is None:
        return None
    return lambda last, place: fit({"before": last, "place": place, **values})


def short_way(whole_of: Callable[[int], tuple[dict[str, int], int] | None],
              asked: dict[str, int]) -> tuple[Tree | None, int]:
    """A way from what is seen of a doing to what comes of it. ``whole_of``: does a small one by
    hand, by its length. Gives (the way, how many guesses missed)."""
    done = [whole_of(n) for n in range(1, GUESS + TRY + 1)]
    if None in done:
        return None, 0
    names = {name: tuple(seen[name] for seen, _ in done) for name in done[0][0]}
    names |= _own(len(done))
    goal, missed, held, size = tuple(out for _, out in done), 0, [], None
    for tree, values in _ways_to(names, SIZE):
        if size is not None and len(tree) > size:
            break
        if values[:GUESS] != goal[:GUESS]:
            continue
        if values == goal:
            held.append(tree)
            size = len(tree)
        else:
            missed += 1
    said = {t({**asked, "1": 1, "2": 2}) for t in held}
    return (held[0], missed) if len(said) == 1 and None not in said else (None, missed)


def whole_row(terms: list[int], last: int | None, way: Way) -> Found | None:
    """The whole of a row that begins with ``terms`` and goes on in the same way to ``last``
    (``None``: the terms are all there is)."""
    if (goes := goes_by(terms)) is None:
        return None
    row, up = [terms[0]], terms[1] > terms[0]
    while len(row) < len(terms) if last is None else row[-1] != last:
        after = goes(row[-1], len(row) + 1)
        if after is None or len(row) > FAR or last is not None and (
                after == row[-1] or (after > last if up else after < last)):
            return None  # it never comes to the last one
        row.append(after)
    if last is None and row != terms or len(row) < len(terms):
        return None
    last, small, wholes, steps = row[-1], [terms[0]], [terms[0]], 0

    def by_hand(n: int) -> tuple[dict[str, int], int] | None:
        nonlocal steps
        while len(small) < n:
            after = goes(small[-1], len(small) + 1)
            if after is None or (whole := way(wholes[-1], after)) is None:
                return None
            small.append(after)
            wholes.append(whole)
            steps += 1
        return {"many": n, "first": small[0], "last": small[n - 1]}, wholes[n - 1]

    asked = {"many": len(row), "first": row[0], "last": last}
    short, missed = short_way(by_hand, asked) if len(row) >= LONG else (None, 0)
    if short is None:  # no short way was seen: one by one, then
        whole = row[0]
        for one in row[1:]:
            whole = way(whole, one)
        return None if whole is None else Found(whole, len(row), steps=len(row) - 1, thrown=missed)
    whole = short({**asked, "1": 1, "2": 2})
    return Found(whole, len(row), short, tuple(asked.items()),
                 _grows_so(short, terms, goes, way), steps, missed)


# why it is so


def _opened(tree: Tree, given: dict[str, dict[int, Fraction]]) -> dict[int, Fraction] | None:
    """A tree with its brackets opened: so much of each power of the row's length."""
    if tree.way is None:
        return given.get(tree.name) or {0: Fraction(int(tree.name))}
    one, other = _opened(tree.left, given), _opened(tree.right, given)
    if one is None or other is None:
        return None
    kind = _kind(tree.way)
    if kind in {"+", "-"}:
        out = dict(one)
        for power, much in other.items():
            out[power] = out.get(power, Fraction()) + (much if kind == "+" else -much)
    elif kind == "*":
        out = {}
        for (p, a), (q, b) in itertools.product(one.items(), other.items()):
            out[p + q] = out.get(p + q, Fraction()) + a * b
    elif kind == "/" and set(other) == {0} and other[0]:
        out = {p: a / other[0] for p, a in one.items()}
    else:
        return None
    return {p: a for p, a in out.items() if a}


def _kind(way: Way) -> str | None:
    return next((sign for sign, (a, b, c) in {
        "+": (6, 2, 8), "-": (6, 2, 4), "*": (6, 2, 12), "/": (6, 2, 3)}.items()
        if way(a, b) == c), None)


def _grows_so(tree: Tree, terms: list[int], goes, way: Way) -> bool:
    """Right for a row of one, and with one more in the row it is more by just that one: then it
    is right for a row of any length. Told only of rows whose every one is so much more than the
    one before."""
    gap = terms[1] - terms[0]
    steady = all(goes(terms[0] + (k - 2) * gap, k) == terms[0] + (k - 1) * gap
                 for k in (*range(2, 12), 97, 1000) if terms[0] + (k - 1) * gap >= 0)
    if _kind(way) != "+" or not steady:
        return False
    n, first = {1: Fraction(1)}, {0: Fraction(terms[0])}

    def told(length: dict[int, Fraction]) -> tuple[dict | None, dict]:
        last = {0: Fraction(terms[0] - gap) + gap * length.get(0, 0), 1: Fraction(gap)}
        return _opened(tree, {"many": length, "first": first, "last": last}), last

    (now, _), (then, added) = told(n), told({1: Fraction(1), 0: Fraction(1)})
    if now is None or then is None:
        return False
    more = {p: then.get(p, Fraction()) - now.get(p, Fraction()) for p in {*now, *then}}
    grows = {p: a for p, a in more.items() if a} == {p: a for p, a in added.items() if a}
    return grows and sum(now.values()) == terms[0]
