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
    # (a way that is not proved is a guess: the row was walked all the same, and it agreed)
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
    simplest way there is. It is not known where two as simple part further on, or where the way
    is made of more pieces than there are steps to see it by: some such way fits any numbers."""
    if len(terms) < 3:
        return None
    after = tuple(terms[1:])
    seen, gap = len(after), abs(terms[1] - terms[0])
    # (two made-up cases more, so that ways that only look the same so far are told apart)
    names = {"before": (*terms[:-1], 5040, 55440), "place": (*range(2, len(terms) + 1), 12, 30),
             **_own(seen + 2), "gap": (gap,) * (seen + 2)}
    fit: list[Tree] = []

    def goes(tree: Tree, last: int, place: int) -> int | None:
        return tree({"before": last, "place": place, "1": 1, "2": 2, "gap": gap})

    for tree, values in _ways_to(names, min(3, seen)):
        if fit and len(tree) > len(fit[0]):
            break
        if values[:seen] == after and (
                "before" in tree.names or goes(tree, 0, 1) == terms[0]):
            fit.append(tree)  # (what goes by the place alone tells the first one too)

    if not fit:
        return None
    ahead = {tree: terms[-1] for tree in fit}
    for place in range(len(terms) + 1, len(terms) + 9):
        ahead = {t: None if last is None else goes(t, last, place) for t, last in ahead.items()}
        if len(set(ahead.values())) > 1:
            return None
    return lambda last, place: goes(fit[0], last, place)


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
    gap = terms[1] - terms[0]
    steady = _steady(goes, terms[0], gap)
    if last is not None and steady and gap:  # how long it is has a short way too
        many = _how_long(terms[0], abs(gap), last, up=gap > 0) or 0
        if many < len(terms):
            return None
    else:
        if (row := _walked(terms, last, goes)) is None:
            return None
        many, last = len(row), row[-1]
    small, wholes, steps = [terms[0]], [terms[0]], 0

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

    asked = {"many": many, "first": terms[0], "last": last}
    short, missed = short_way(by_hand, asked) if many >= LONG else (None, 0)
    whole = None if short is None else short({**asked, "1": 1, "2": 2})
    if short is not None and steady and _grows_so(short, terms, way):
        return Found(whole, many, short, tuple(asked.items()), True, steps, missed)
    # no short way was seen, or it is only a guess that has not missed yet: one by one, then
    if (row := _walked(terms, last, goes)) is None:
        return None
    walked = row[0]
    for one in row[1:]:
        walked = way(walked, one)
    if walked is None:
        return None
    if whole != walked:
        short, missed = None, missed + (whole is not None)
    return Found(walked, many, short, tuple(asked.items()), steps=many - 1, thrown=missed)


def _walked(terms: list[int], last: int | None, goes) -> list[int] | None:
    """The row one by one up to ``last`` (or all that is written); ``None``: it never comes
    there."""
    row, up = [terms[0]], terms[1] > terms[0]
    while len(row) < len(terms) if last is None else row[-1] != last:
        after = goes(row[-1], len(row) + 1)
        if after is None or len(row) > FAR or last is not None and (
                after == row[-1] or (after > last if up else after < last)):
            return None
        row.append(after)
    return None if last is None and row != terms or len(row) < len(terms) else row


def _steady(goes, first: int, gap: int) -> bool:
    """Whether every one is so much more than the one before."""
    return all(goes(first + (k - 2) * gap, k) == first + (k - 1) * gap
               for k in (*range(2, 12), 97, 1000) if first + (k - 1) * gap >= 0)


def _how_long(first: int, gap: int, last: int, up: bool) -> int | None:
    """How many there are in a steady row, by its ends; tried on small ones as any other way."""
    base = first if up else first + (GUESS + TRY) * gap  # (a small one must have where to go down)

    def small(n: int) -> tuple[dict[str, int], int]:
        far = base + (n - 1) * gap if up else base - (n - 1) * gap
        return {"span": abs(far - base), "gap": gap}, n

    if last != first and (last > first) != up:
        return None
    return (way := short_way(small, asked := {"span": abs(last - first), "gap": gap})[0]) and way(
        {**asked, "1": 1, "2": 2})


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


def _grows_so(tree: Tree, terms: list[int], way: Way) -> bool:
    """Right for a row of one, and with one more in a steady row it is more by just that one: then
    it is right for a row of any length."""
    gap = terms[1] - terms[0]
    if _kind(way) != "+":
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


def why(
        found: Found, terms: list[int], letter: str,
) -> tuple[Tree, list[tuple[Tree, Tree]]] | None:
    """Why the short way is right for a row of any length: (the last one of a row so long, what is
    the same as what): it is right for a row of one, and one more in the row adds just that one."""
    if not found.proved:
        return None
    ways = {_kind(way): way for way in WAYS}
    first, gap = terms[0], terms[1] - terms[0]

    def made(sign: str, one: Tree, other: Tree) -> Tree:
        return Tree(way=ways[sign], left=one, right=other)

    def last(before: int) -> Tree:  # so much stands before the first step
        long = Tree(letter)
        far = long if abs(gap) == 1 else made("*", long, Tree(str(abs(gap))))
        if gap == 0:
            return Tree(str(first))
        if gap < 0:
            return made("-", Tree(str(before)), far)
        return far if not before else made(
            "+" if before > 0 else "-", far, Tree(str(abs(before))))

    def whole(length: Tree, end: Tree) -> Tree:
        return found.way.with_names({"many": length, "first": Tree(str(first)), "last": end})

    end, added = last(first - gap), last(first)
    one = Tree("1")
    return end, [
        (Tree(str(first)), whole(one, Tree(str(first)))),
        (made("+", whole(Tree(letter), end), added),
         whole(made("+", Tree(letter), one), added))]
