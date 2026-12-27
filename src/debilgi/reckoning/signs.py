"""Signs are one more language for what is done with heaps: «5 - 2 = 3».

What a sign means is not told. It is the one way of ``heaps`` that comes out right in every line
of a lesson, and which of two signs is done first is found the same way: by the lines where the
other order would not come out. Where the lines do not settle it, it is not known, and a line that
hangs on it is not reckoned. A letter is a heap nobody counted yet.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

from debilgi.language import thinking
from debilgi.reckoning import polynomial
from debilgi.reckoning.heaps import WAYS, Tree, Turns, Way

_TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\w\s]")
_LEFT, _RIGHT = "(", ")"


class NotKnown(Exception):
    """A line hangs on what the lessons did not settle; the message says on what."""


@dataclass
class Signs:
    same: str = ""  # the sign both sides of which are one heap
    means: dict[str, Way] = field(default_factory=dict)
    first: dict[frozenset[str], str] = field(default_factory=dict)  # of two signs, the one done
    turns: Turns = field(default_factory=Turns)

    @classmethod
    def learn(cls, lines) -> Signs:
        """``lines``: true ones, as they are written in a lesson."""
        self = cls()
        rows = [_TOKEN.findall(line) for line in lines]
        marks = [{t for t in row if not t.isalnum()} - {_LEFT, _RIGHT} for row in rows]
        once = set.intersection(*marks) if marks else set()
        for same in sorted(once):
            # the one sign that stands once in every line, both sides of it alike
            self.same = same
            if all(row.count(same) == 1 for row in rows) and self._settle(rows):
                return self
        self.same, self.means, self.first = "", {}, {}
        return self

    def _settle(self, rows) -> bool:
        fits: dict[str, list[Way]] = {}
        for sign in {t for row in rows for t in row if not t.isalnum()} - {
                self.same, _LEFT, _RIGHT}:
            alone = [row for row in rows if {t for t in row if not t.isalnum()} - {
                _LEFT, _RIGHT} == {sign, self.same}]
            fits[sign] = [w for w in WAYS if alone and all(
                self._true(row, {sign: w}) for row in alone)]
        if any(not ways for sign, ways in fits.items()):
            return False
        self.means = {sign: ways[0] for sign, ways in fits.items() if len(ways) == 1}
        for one, other in itertools.combinations(sorted(self.means), 2):
            pair = frozenset((one, other))
            both = [row for row in rows if {t for t in row if not t.isalnum()} - {
                _LEFT, _RIGHT, self.same} == pair]
            orders = {f: all(self._true(row, self.means, {pair: f}) for row in both)
                      for f in (one, other, "")}  # "": as they stand, from the left
            right = [f for f, holds in orders.items() if holds]
            if len(right) == 1:
                self.first[pair] = right[0]
        return bool(self.means)

    def _true(self, row, means, first=None) -> bool:
        at = row.index(self.same)
        try:
            sides = [self._tree(side, means, first or {})({}) for side in (row[:at], row[at + 1:])]
        except NotKnown:
            return False
        return sides[0] is not None and sides[0] == sides[1]

    def _tree(self, tokens, means=None, first=None) -> Tree:
        """The tokens as a tree: signs of a line are done in the order the lessons settled."""
        means = self.means if means is None else means
        first = self.first if first is None else first
        items: list = []  # trees and signs by turns
        i = 0
        while i < len(tokens):
            if tokens[i] == _LEFT:
                depth, end = 1, i + 1
                while end < len(tokens) and depth:
                    depth += {_LEFT: 1, _RIGHT: -1}.get(tokens[end], 0)
                    end += 1
                if depth:
                    raise NotKnown(_LEFT)
                items.append(self._tree(tokens[i + 1:end - 1], means, first))
                i = end
                continue
            items.append(Tree(tokens[i]) if tokens[i].isalnum() else tokens[i])
            i += 1
        if not items or len(items) % 2 == 0 or any(
                isinstance(t, Tree) == bool(n % 2) for n, t in enumerate(items)):
            raise NotKnown(" ".join(tokens))
        while len(items) > 1:
            signs = items[1::2]
            for sign in signs:
                if sign not in means:
                    raise NotKnown(sign)
            at = 0
            while at + 1 < len(signs):
                here, after = signs[at], signs[at + 1]
                pair = frozenset((here, after))
                if here != after and pair not in first:
                    # does it matter? «2 + 3 - 1» comes out the same whichever is first
                    raise NotKnown(f"{here} {after}")
                if here == after or first[pair] in {here, ""}:
                    break
                at += 1
            left, sign, right = items[2 * at:2 * at + 3]
            items[2 * at:2 * at + 3] = [Tree(way=means[sign], left=left, right=right)]
        return items[0]

    # asked

    def sides(self, line: str) -> tuple[Tree, Tree | None]:
        tokens = _TOKEN.findall(line)
        if self.same in tokens:
            at = tokens.index(self.same)
            left, right = tokens[:at], tokens[at + 1:]
            return self._tree(left), self._tree(right) if right and right != ["?"] else None
        return self._tree(tokens), None

    def reckon(self, line: str) -> int | None:
        """«5 - 2», «5 - 2 = ?»: how many it is; «x + 2 = 5»: how many the letter is. ``None``:
        it cannot be, or more than one would do."""
        left, right = self.sides(line)
        letters = {n for t in (left, right) if t for n in t.names if not n.isdigit()}
        if not letters:
            return left({}) if right is None else None
        if len(letters) > 1 or right is None:
            raise NotKnown(", ".join(sorted(letters)))
        letter = letters.pop()
        # A bounded scan finding one root cannot prove it is the only root.
        # Normalize the supported exact polynomial sublanguage, then check
        # every formal candidate against the original partial heap domain.
        a, b = _heap_polynomial(left, letter), _heap_polynomial(right, letter)
        if a is not None and b is not None and (difference := polynomial.add(a, b, subtract=True)) is not None:
            roots = polynomial.roots(difference)
            if roots is not None:
                valid = []
                for x in roots:
                    if x.denominator == 1 and x >= 0:
                        n = int(x)
                        result = left({letter: n})
                        if result is not None and result == right({letter: n}):
                            valid.append(n)
                return valid[0] if len(valid) == 1 else None
        # A single-occurrence inverse is a uniqueness argument only along
        # injective registered native operations on their supported domain.
        for tree, other in ((left, right), (right, left)):
            if letter not in other.names and _heap_injective(tree, letter) and (
                    turned := self.turns.solved(tree, "\0", letter)) is not None:
                value = other({})
                found = turned({"\0": value}) if value is not None else None
                if type(found) is int and found >= 0:
                    result = left({letter: found})
                    if result is not None and result == right({letter: found}):
                        return found
        return None

    def turned(self, formula: str, wanted: str) -> str | None:
        """The formula told of another of its letters: «S = v * t», t → «t = S / v»."""
        left, right = self.sides(formula)
        if left.way is not None or right is None:
            left, right = right, left
        if left is None or left.way is not None:
            return None
        found = self.turns.solved(right, left.name, wanted)
        return found and f"{wanted} {self.same} {self.say(found)}"

    def say(self, tree: Tree) -> str:
        """A tree in signs, with brackets where without them it would be read another way."""
        if tree.way is None:
            return tree.name
        sign = next((s for s, w in self.means.items() if w is tree.way), None)
        if sign is None:
            raise NotKnown(tree.way.made)
        parts = [self.say(t) for t in (tree.left, tree.right)]
        for closed in itertools.product((False, True), repeat=2):
            said = f" {sign} ".join(
                f"({p})" if c else p for p, c in zip(parts, closed, strict=True))
            try:
                if self._tree(_TOKEN.findall(said)) == tree:
                    return said
            except NotKnown:
                continue
        return said


# Exact algebraic certificates over the registered heap Ways. Formal extension
# over Q never proves feasibility of a partial heap subtract/divide; reckon
# verifies integer-domain candidates against the native trees above.
def _heap_polynomial(tree: Tree, letter: str):
    nodes = 0

    def visit(node):
        nonlocal nodes
        nodes += 1
        if nodes > 256 or not thinking.goes_on():
            return None
        if node.way is None:
            return polynomial.VARIABLE if node.name == letter else polynomial.constant(node({}))
        if node.way not in WAYS:
            return None
        a, b = visit(node.left), visit(node.right)
        if a is None or b is None:
            return None
        index = WAYS.index(node.way)
        if index < 2:
            return polynomial.add(a, b, subtract=index == 1)
        return polynomial.multiply(a, b) if index == 2 else polynomial.divide(a, b)

    return visit(tree)


def _heap_injective(tree: Tree, letter: str) -> bool:
    if tree.names.count(letter) != 1:
        return False
    while tree.way is not None:
        if tree.way not in WAYS or not thinking.goes_on():
            return False
        left = letter in tree.left.names
        other = (tree.right if left else tree.left)({})
        if type(other) is not int or other < 0 or (WAYS.index(tree.way) in (2, 3) and other == 0):
            return False
        tree = tree.left if left else tree.right
    return True
