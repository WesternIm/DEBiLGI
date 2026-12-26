"""What can be done with a heap of things, and what follows from it.

Given are three things a hand can do and an eye can see: put one more, take one away, tell
whether two heaps are the same. All else is made of them here. A deed done over and over is a new
deed («put one more, b times»); that deed done over and over from an empty heap is another («b
heaps of a»); and what undoes a deed is found by trying («what was it before?»). None of these
has a name or a sign: a sign or a word gets its deed from cases (``find``, ``signs``, ``stories``).

A way slow in the counting is practised: where a movement the machine has ready gives the same on
every small heap, it is done by that movement from then on, as a hand that learnt a movement no
longer thinks over each step.
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field

SMALL = 7  # heaps up to this are counted through one by one
_TRIED = 400  # as far as a heap is looked for by trying


def one_more(heap: int) -> int | None:
    return heap + 1


def one_less(heap: int) -> int | None:
    return heap - 1 if heap else None  # there is nothing to take


# what the machine moves at once; which of them does what is found by practice
_READY: tuple[Callable[[int, int], int | None], ...] = (
    operator.add,
    lambda a, b: a - b if a >= b else None,
    operator.mul,
    lambda a, b: a // b if b and not a % b else None,
)


@dataclass(frozen=True, eq=False)
class Way:
    """A deed with two heaps: what is left of it, or ``None`` where it cannot be done."""

    slow: Callable[[int, int], int | None]
    made: str  # what it is made of, for telling
    of: Way | None = None
    quick: Callable[[int, int], int | None] | None = None

    def __call__(self, a: int | None, b: int | None) -> int | None:
        if a is None or b is None:
            return None
        return (self.quick or self.slow)(a, b)

    def nearest(self, a: int | None, b: int | None) -> int | None:
        """Where nothing gives just so many when done (100 by forties), the most that is not too
        many. A way that undoes no other has no such."""
        if a is None or b is None or self.made != "undone" or (exact := self(a, b)) is not None:
            return None if a is None or b is None or self.made != "undone" else exact
        done = [self.of(x, b) for x in (0, 1)]
        if None in done or not done[0] <= a or done[0] >= done[1]:
            return None  # it does not grow
        low, high = 0, 1
        while self.of(high, b) <= a:
            low, high = high, high * 2
        while high - low > 1:
            half = (low + high) // 2
            low, high = (half, high) if self.of(half, b) <= a else (low, half)
        return low


def _over(step: Callable[[int], int | None], made: str) -> Way:
    def do(a: int, b: int) -> int | None:
        heap: int | None = a
        for _ in range(b):
            if (heap := step(heap)) is None:
                return None
        return heap

    return Way(do, made)


def _piled(way: Way) -> Way:
    def do(a: int, b: int) -> int | None:
        heap: int | None = 0
        for _ in range(b):
            heap = way(heap, a)
        return heap

    return Way(do, "piled", way)


def _undone(way: Way) -> Way:
    """What was there before ``way`` was done with b and gave a. Where many could have been, it
    cannot be told."""

    def do(a: int, b: int) -> int | None:
        found = [x for x in range(min(a, _TRIED) + 2) if way(x, b) == a]
        return found[0] if len(found) == 1 else None

    return Way(do, "undone", way)


def _on_small(way: Callable, upto: int = SMALL) -> tuple:
    return tuple(way(a, b) for a in range(upto) for b in range(upto))


def _practised(way: Way) -> Way:
    done = _on_small(way)
    return next((Way(way.slow, way.made, way.of, ready) for ready in _READY
                 if _on_small(ready) == done), way)


def made_ways(rounds: int = 2) -> tuple[Way, ...]:
    """All ways made of the three things given in so many rounds, each once: two that do the same
    on every small heap are one way, the simpler of them."""
    known: dict[tuple, Way] = {}

    def keep(way: Way) -> None:
        done = _on_small(way)
        # what never changes with one of the heaps is no deed with two
        if any(len({done[a * SMALL + b] for a in range(SMALL)}) > 1 for b in range(SMALL)) and any(
                len(set(done[a * SMALL:(a + 1) * SMALL])) > 1 for a in range(SMALL)):
            known.setdefault(done, _practised(way))

    keep(_over(one_more, "more"))
    keep(_over(one_less, "less"))
    for _ in range(rounds):
        for way in list(known.values()):
            if way.made != "less" and way.made != "undone" and way.quick is not None:
                keep(_piled(way))
                keep(_undone(way))
    # one deed grows faster than any story tells of: only what was practised is kept in hand
    return tuple(w for w in known.values() if w.quick is not None)


WAYS = made_ways()


# what depends on what


@dataclass(frozen=True)
class Tree:
    """How one number comes of others: a place (``name``; a number of its own stands for itself),
    or a way done with two trees."""

    name: str = ""
    way: Way | None = None
    left: Tree | None = None
    right: Tree | None = None

    def __call__(self, given: Mapping[str, int]) -> int | None:
        if self.way is None:
            return int(self.name) if self.name.isdigit() else given.get(self.name)
        return self.way(self.left(given), self.right(given))

    def nearest(self, given: Mapping[str, int]) -> int | None:
        """What it gives, or the most that is not too many (``Way.nearest``)."""
        return self(given) if self.way is None else self.way.nearest(
            self.left(given), self.right(given))

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,) if self.way is None else self.left.names + self.right.names

    def __len__(self) -> int:
        return 1 if self.way is None else len(self.left) + len(self.right)

    def with_names(self, names: Mapping[str, Tree]) -> Tree:
        if self.way is None:
            return names.get(self.name, self)
        return Tree(way=self.way, left=self.left.with_names(names),
                    right=self.right.with_names(names))


def trees(names: Iterable[str], size: int, ways: tuple[Way, ...] = WAYS) -> Iterator[Tree]:
    """Every tree of so many places, each of the names at one place at most."""
    names = tuple(names)
    if size == 1:
        yield from (Tree(n) for n in names)
        return
    for here in range(1, size):
        for on_left in itertools.combinations(names, here):
            rest = [n for n in names if n not in on_left]
            lefts = [t for t in trees(on_left, here, ways)]
            for right in trees(rest, size - here, ways):
                for left in lefts:
                    yield from (Tree(way=w, left=left, right=right) for w in ways)


Case = tuple[Mapping[str, int], int]


def _equivalence_key(tree: Tree) -> tuple:
    """A sufficient equality certificate on the exact native numeric domain.

    Structural identity and the actual +/* operator identities justify
    associative/commutative normalization. Do not reorder partial minus,
    division or an opaque Way; .made and finite samples aren't identities.
    The key is in-process only, not a serialized operation identity.
    """
    if type(tree) is not Tree:
        return "opaque", id(tree)
    if tree.way is None:
        return "leaf", tree.name
    left, right = _equivalence_key(tree.left), _equivalence_key(tree.right)
    quick = tree.way.quick
    if type(tree.way) is Way and (quick is operator.add or quick is operator.mul):
        tag = "sum" if quick is operator.add else "product"
        parts = (*(left[1] if left[0] == tag else (left,)),
                 *(right[1] if right[0] == tag else (right,)))
        return tag, tuple(sorted(parts))
    return "way", id(tree.way), left, right


def _alike(one: Tree, other: Tree) -> bool:
    """Proved structural/AC equivalence, not universal inference from probes."""
    return _equivalence_key(one) == _equivalence_key(other)


def _sample_alike(one: Tree, other: Tree) -> bool:
    """Probe for counterexamples only; agreement does not prove equivalence."""
    names = sorted({*one.names, *other.names})
    return all(one(g) == other(g) for heaps in itertools.product(
        (0, 1, 2, 3, 5), repeat=len(names)) for g in (dict(zip(names, heaps, strict=True)),))


def unlike(some: Iterable[Tree]) -> tuple[Tree, ...]:
    """Without those proved equal to one before; keep unproved alternatives."""
    kept: list[Tree] = []
    for tree in some:
        if not any(_alike(tree, k) for k in kept):
            kept.append(tree)
    return tuple(kept)


def find(cases: Iterable[Case], upto: int = 3, ways: tuple[Way, ...] = WAYS) -> Tree | None:
    """The simplest way the answer comes of what was given in every case. ``None`` where there is
    none, or where the cases leave alternatives not proved equivalent («2 and 2 give 4»)."""
    cases = tuple(cases)
    if not cases:
        return None
    names = [n for n in cases[0][0] if all(n in given for given, _ in cases)]
    for size in range(1, min(upto, len(names)) + 1):
        fit = [t for t in trees(names, size, ways) if all(t(g) == out for g, out in cases)]
        if fit:
            return fit[0] if all(_alike(fit[0], t) for t in fit[1:]) else None
    return None


# turning it round


@dataclass
class Turns:
    """What undoes each way, from either side, found by trying on small heaps and kept."""

    ways: tuple[Way, ...] = WAYS
    found: dict = field(default_factory=dict)

    def back(self, way: Way, left: bool) -> Tree | None:
        """The tree of «out» and «other» that gives the left (or right) of ``way``'s two."""
        if (way, left) not in self.found:
            seen = [({"out": out, "other": b if left else a}, a if left else b)
                    for a in range(1, SMALL) for b in range(1, SMALL)
                    if (out := way(a, b)) is not None]
            self.found[way, left] = find(seen, 2, self.ways)
        return self.found[way, left]

    def solved(self, tree: Tree, out: str, wanted: str) -> Tree | None:
        """``out`` = ``tree``: the same told of the ``wanted`` place (S = v · t → t = S / v)."""
        if tree.names.count(wanted) != 1 or out in tree.names:
            return None
        so_far = Tree(out)
        while tree.way is not None:
            left = wanted in tree.left.names
            back = self.back(tree.way, left)
            if back is None:
                return None
            so_far = back.with_names({"out": so_far, "other": tree.right if left else tree.left})
            tree = tree.left if left else tree.right
        return so_far


# what always holds


def laws(ways: tuple[Way, ...] = WAYS, letters: str = "ab") -> tuple[list, list]:
    """Pairs of trees over the same letters that never parted, and those that looked the same on
    a case or two and then missed: one miss is enough. (kept, thrown out)"""
    kept, thrown = [], []
    made = [t for t in trees(letters, len(letters), ways)]
    first = dict(zip(letters, (2, 2, 2, 2), strict=False))
    for one, other in itertools.combinations(made, 2):
        if one(first) != other(first) or one(first) is None:
            continue  # nobody would think of it
        if _alike(one, other):
            kept.append((one, other))
        elif not _sample_alike(one, other) or not _holds_on_large(one, other):
            thrown.append((one, other))
        # No claim either way for finite agreement without an equality proof.
    return kept, thrown


def _holds_on_large(one: Tree, other: Tree) -> bool:
    names = sorted(set(one.names))
    return all(one(g) == other(g) for heaps in itertools.product(
        (7, 24, 96, 480), repeat=len(names)) for g in (dict(zip(names, heaps, strict=True)),))
