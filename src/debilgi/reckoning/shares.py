"""Numbers that are parts, and what people ask of them (``DEBILGI_THOUGHT_SHARES``): «20% от 50»,
«2,5 * 4», «3x + 7 = 1», «Билет стоил 500, цена выросла на 20%. Сколько стоит билет?».

A thing may be cut, so a number may be a part of one; each deed of ``heaps`` goes on being itself
there. Signs and the words that stand for them («%», «²», «от», «половина», «корень из») are
learnt from true lines of a lesson: a new one is the one deed with two numbers, or with one number
and always the same other, that every line with it comes out by. What is done first is learnt from
the lines where another order would not come out, and what they do not settle is not reckoned.

An equation is a wish: which number makes both sides one. It is found by trying where the sides
part evenly, by going back deed by deed, or by a number that was found and what is left without it;
found or not, it is put in its place and looked at. No formula for it is told.

What is asked in words is found from a lesson of requests with their answers. The numbers of a
request are told apart by how they stand («от 48», «на 25%»); of the ways to put them together the
one is taken that gives the answer of most requests said alike. No percent formula is told either.
"""

from __future__ import annotations

import itertools
import math
import operator
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from debilgi.language import thinking
from debilgi.reckoning import measures, polynomial
from debilgi.reckoning.heaps import SMALL, WAYS, Tree, Turns, Way, trees

_LESSONS = Path(__file__).resolve().parents[3] / "scripts" / "offline" / "lessons"
_TOKEN = re.compile(
    r"(?P<num>\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d,.]\d|\d)|\d+(?:[.,]\d+)?)|(?P<mark>[²³])"
    r"|(?P<word>[A-Za-z](?=-[A-Za-z](?![^\W\d_]))|[^\W\d_²³]+(?:-[^\W\d_]+)*)|(?P<sign>\S)")
_SPELLED = {"×": "*", "·": "*", "∙": "*", "÷": "/", "−": "-", "–": "-", "—": "-"}
_ALONE, _BEFORE, _AFTER, _BETWEEN = "alone", "before", "after", "between"
_OF_TWO = "of two"  # («остаток от деления 17 на 5», «НОД(12, 18)»: words before, words between)
_SO_MANY = "n!"  # («5!» and no cry)
_SILENT = ("",)
_OPEN, _SHUT, _SAME = "(", ")", "="
_STOPS = frozenset(".,;:?!…«»\"\n")
_FAR = 100  # a sign that always has the same other number: up to this it is looked for
_HUGE = 10 ** 400  # (of memory, not of what is known)
_SURE = 3.0  # so many times likelier than that something else is asked
_MAY = 0.2
NOTHING = "-"
_HOW_MANY = "сколько"
_SHOWN = 3  # so many requests show what they have in common
_SAID_OF = "the deed told of"  # «Маша |отдала| 20%. Сколько |отдала| Маша?»
_NOT_OF = "the ones it did not befall"  # («Сгорело 12%. Сколько |не сгорело|?»)
_KIND = "what the part is"
_OF_ELSE = "a part of a thing not named before"  # («8 яблок. Съел половину |торта|.»)
_WHOLE = "the whole"  # asked how many there are of what a part was told of


class NotKnown(Exception):
    """The lesson did not settle it."""


class Unsettled(NotKnown):
    """Which of two signs is done first was never shown."""

    def __init__(self, *pair) -> None:
        super().__init__(str(pair))
        self.pair = pair


# --- the deeds, on parts too ---------------------------------------------------------------------


def _power(a, b):
    if b != int(b) or abs(b) > 64 or (a == 0 and b < 0) or abs(a) > 10 ** 6:
        return None
    return Fraction(a) ** int(b)


def _root(a, b):
    """Exact rational root; principal nonnegative even root, signed odd root.

    A root is defined only when both integer components are perfect powers.
    The explicit bit bound is a resource limit, not a numerical approximation.
    It covers every integer base/exponent admitted by _power.
    """
    if b != int(b) or not 0 < b <= 64:
        return None
    degree, value = int(b), Fraction(a)
    if value < 0 and degree % 2 == 0:
        return None

    def whole(n: int) -> int | None:
        if n < 2 or degree == 1:
            return n
        if n.bit_length() > 4096:
            return None
        if degree == 2:
            candidate = math.isqrt(n)
            return candidate if candidate * candidate == n else None
        if degree >= n.bit_length():
            return None
        low, high = 1, 1 << ((n.bit_length() + degree - 1) // degree)
        while low <= high:
            middle = (low + high) // 2
            raised = middle ** degree
            if raised == n:
                return middle
            if raised < n:
                low = middle + 1
            else:
                high = middle - 1
        return None

    up, down = whole(abs(value.numerator)), whole(value.denominator)
    return None if up is None or down is None else Fraction(-up if value < 0 else up, down)


# movements the machine has ready for parts; which deed each does is found by practice (``heaps``)
_READY: tuple[Callable, ...] = (
    operator.add, operator.sub, operator.mul, lambda a, b: Fraction(a) / b if b else None,
    _power, _root)


def _raised() -> Way:
    """«times», done over and over from the number that it leaves as it is."""
    times = next(w for w in WAYS if w.quick is not None and w(2, 3) == 6)
    start = next(e for e in range(SMALL) if all(times(e, a) == a for a in range(SMALL)))

    def do(a: int, b: int) -> int | None:
        heap: int | None = start
        for _ in range(b):
            heap = times(heap, a)
        return heap

    return Way(do, "piled", times)


def _ways() -> tuple[Way, ...]:
    raised = _raised()

    def back(a: int, b: int) -> int | None:
        found = [x for x in range(SMALL) if raised(x, b) == a]
        return found[0] if len(found) == 1 else None

    kept = []
    for way in (*WAYS, raised, Way(back, "undone", raised)):
        small = [(a, b, way(a, b)) for a in range(SMALL) for b in range(SMALL)]
        ready = next((r for r in _READY if all(
            r(a, b) == out for a, b, out in small if out is not None)), None)
        if ready is not None:
            kept.append(Way(way.slow, way.made, way.of, ready))
    return tuple(kept)


SIGN_WAYS = _ways()


def _whole(*numbers) -> bool:
    return all(n == int(n) for n in numbers)


def _is_raised_to(a, b):
    """The other side of ``_power``: not what was raised, but how many times."""
    if a <= 0 or b <= 0 or b == 1:
        return None
    return next((Fraction(n) for k in range(65) for n in (k, -k) if Fraction(b) ** n == a), None)


def _in_a_row(a, _):
    """All from one to it, times one another."""
    return Fraction(math.factorial(int(a))) if a >= 0 and _whole(a) and a <= 200 else None


# deeds that come of those above by many steps. Their names are not told: a word or a sign gets one
# of them from the lines of the lesson, as any other. They are not turned round for an unknown.
MORE_WAYS = tuple(Way(do, "more", None, do) for do in (
    lambda a, b: a - b * (a // b) if b > 0 else None,  # what is left
    lambda a, b: Fraction(a // b) if b > 0 else None,  # how many whole times
    lambda a, b: Fraction(math.gcd(int(a), int(b))) if _whole(a, b) and a > 0 and b > 0 else None,
    lambda a, b: Fraction(math.lcm(int(a), int(b))) if _whole(a, b) and a > 0 and b > 0 else None,
    max, min, _is_raised_to,
    lambda a, _: abs(a), _in_a_row))
ASKED_WAYS = SIGN_WAYS[:-2]  # what people do with numbers told in words


# --- a line as a tree ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    kind: str  # num, word, sign
    text: str
    key: str  # a word as it stands in a dictionary
    start: int
    end: int
    value: Fraction | None = None
    sort: str = ""  # what it is, where the word before it says so


@dataclass(frozen=True)
class Sign:
    place: str
    way: Way | None = None
    other: Fraction | None = None  # the number that is always the other one
    on_left: bool = False
    value: Fraction | None = None  # a word that is a number by itself

    def __call__(self, one: Fraction | None) -> Fraction | None:
        if one is None:
            return None
        return self.way(self.other, one) if self.on_left else self.way(one, self.other)


@dataclass(frozen=True)
class Node:
    value: Fraction | None = None
    letter: str = ""
    name: tuple[str, ...] = ()  # the word that stands for the number
    sign: tuple[str, ...] | None = None
    place: str = ""
    left: Node | None = None
    right: Node | None = None
    closed: bool = False  # it stood in brackets

    @property
    def kind(self) -> str:
        if self.closed or self.place == _BETWEEN:
            return "made"
        if self.sign is not None:
            return "part" if self.place == _AFTER else "made"
        return "letter" if self.letter else "name" if self.name else "number"

    @property
    def letters(self) -> tuple[str, ...]:
        return ((self.letter,) if self.letter else ()) + tuple(
            x for side in (self.left, self.right) if side is not None for x in side.letters)


def _lemma(word: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return (word.casefold() if best is None else best.lemma).replace("ё", "е")


def _things_of(word: str) -> str | None:
    """«Сколько |пирожков|», «6 |рядов|»: things are counted, whatever else is written so."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    if best is None or best.part_of_speech not in {"adjective", "participle", "verb"}:
        return None
    return next((r.lemma.replace("ё", "е") for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())
                 if r.part_of_speech == "noun" and r.case == "genitive"), None)


def _counted(word: str) -> Fraction | None:
    """«две» is two: how the lesson of heaps names the numbers."""
    from debilgi.reckoning.asked import lesson as heaps_lesson
    from debilgi.reckoning.hearing import _number

    known = heaps_lesson()
    many = None if known is None else _number(word.casefold(), known.numbers)
    return None if many is None else Fraction(many)


def tokens(text: str) -> list[Token]:
    found = []
    for part in _TOKEN.finditer(text):
        said, (start, end) = part.group(), part.span()
        if part["num"]:
            value = Fraction(re.sub(r"\s", "", said).replace(",", "."))
            found.append(Token("num", said, said, start, end, value))
        elif part["word"]:
            many = _counted(said) if len(said) > 2 else None
            if many is None and found and (found[-1].kind == "num" or found[
                    -1].key == _HOW_MANY) and (thing := _things_of(said)):
                found.append(Token("word", said, thing, start, end, sort="noun"))
                continue
            found.append(Token("num" if many is not None else "word", said, _lemma(said) if len(
                said) > 1 else said.casefold(), start, end, many))
        else:
            sign = _SPELLED.get(said, said)
            by = text[start - 1:start]
            if sign == "!" and (by.isdecimal() or by == ")") and re.match(
                    r"\s*[-+*/^?=)×·]", text[end:]):
                sign = _SO_MANY
            found.append(Token("sign", sign, sign, start, end))
    return found


def _is_letter(token: Token) -> bool:
    return token.kind == "word" and len(token.text) == 1 and (
        token.text.isascii() or token.text.casefold() == "х")


@dataclass
class Signs:
    more: ClassVar[tuple[Way, ...]] = MORE_WAYS
    known: dict[tuple[tuple[str, ...], str], Sign] = field(default_factory=dict)
    first: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = field(default_factory=dict)
    left_of: dict[tuple[str, ...], set[str]] = field(default_factory=lambda: defaultdict(set))
    pairs: list = field(default_factory=list)  # words of ``_OF_TWO``, the longest first
    beside: set = field(default_factory=set)  # (a sign between, one right after its number)
    turns: Turns = field(default_factory=lambda: Turns(SIGN_WAYS))

    # reading

    def _match(self, line: Sequence[Token], at: int, *places: str) -> tuple | None:
        """The longest known sign that begins here, for the first of the places that has one."""
        for place in places:
            for size in range(min(4, len(line) - at), 0, -1):
                key = tuple(t.key for t in line[at:at + size])
                if (key, place) in self.known and not any(
                        t.kind == "num" and t.text[0].isdigit() for t in line[at:at + size]):
                    return key, place, at + size
        return None

    def tree(self, line: Sequence[Token], new: dict | None = None) -> Node:
        node, at = self._level(line, 0, new)
        if at != len(line):
            raise NotKnown(line[at].text)
        return node

    def _level(self, line, at: int, new) -> tuple[Node, int]:
        """A run of numbers with signs between them, up to a closing bracket."""
        items: list = []
        while True:
            if not items and (sign := self._match(line, at, _BEFORE)) and (
                    sign[0], _BETWEEN) in self.known:
                # («-3^2»: from nothing, as between two)
                items += [Node(self.known[sign[0], _BEFORE].other or Fraction(0)), sign[0]]
                at = sign[2]
            one, at = self._one(line, at, new)
            items.append(one)
            if at >= len(line) or line[at].key == _SHUT:
                return self._in_order(items), at
            if sign := self._match(line, at, _BETWEEN):
                items.append(sign[0])
                at = sign[2]
            elif self._starts(line, at) and not (line[at].kind == "num" and (
                    line[at].text[0].isdigit())):
                items.append(_SILENT)
                self._note(new, _SILENT, _BETWEEN)
            else:
                key, at = self._unknown(line, at)
                self._note(new, key, _BETWEEN)
                items.append(key)

    def _idle(self, key) -> bool:
        """A word before a number that changes nothing in it."""
        sign = self.known[key, _BEFORE]
        return all(sign(Fraction(n)) == n for n in (2, 5, Fraction(1, 3), -3))

    def _starts(self, line, at: int) -> bool:
        token = line[at]
        return token.kind == "num" or token.key == _OPEN or _is_letter(token) or bool(
            self._match(line, at, _ALONE))

    def _unknown(self, line, at: int) -> tuple[tuple[str, ...], int]:
        end = at
        while end < len(line) and not self._starts(line, end) and line[end].key != _SHUT and not (
                self._match(line, end, _BEFORE, _BETWEEN, _AFTER)):
            end += 1
        if end == at:
            raise NotKnown(line[at].text)
        return tuple(t.key for t in line[at:end]), end

    def _note(self, new, key, place) -> None:
        if (key, place) not in self.known:
            if new is None:
                raise NotKnown(" ".join(key))
            new[key, place] = None

    def _of_two(self, line, at: int) -> tuple[Node, int] | None:
        """«НОД чисел 12 и 18», «НОД(12, 18)», «log2(8)»."""
        for (before, between) in self.pairs:
            if tuple(t.key for t in line[at:at + len(before)]) != before:
                continue
            closed = between[0] in {",", ";"}
            to, one = at + len(before) + closed, self._level if closed else self._one
            try:
                left, to = self._inside(line, to, between[0]) if closed else one(line, to, None)
                if between != _SILENT:
                    if tuple(t.key for t in line[to:to + len(between)]) != between:
                        continue
                    to += len(between)
                right, to = one(line, to, None)
            except NotKnown:
                continue
            if closed:
                if to >= len(line) or line[to].key != _SHUT:
                    continue
                to += 1
            return Node(sign=(before, between), place=_OF_TWO, left=left, right=right,
                        closed=True), to
        return None

    def _inside(self, line, at: int, stop: str) -> tuple[Node, int]:
        """A level that ends at a comma of its own."""
        depth, end = 0, at
        while end < len(line) and (depth or line[end].key != stop):
            depth += {_OPEN: 1, _SHUT: -1}.get(line[end].key, 0)
            if depth < 0:
                break
            end += 1
        return self.tree(line[at:end]), end

    def _one(self, line, at: int, new) -> tuple[Node, int]:
        if at >= len(line):
            raise NotKnown("end")
        token = line[at]
        if token.kind != "num" and (two := self._of_two(line, at)):
            node, at = two
        elif token.key == _OPEN:
            node, at = self._level(line, at + 1, new)
            if at >= len(line):
                raise NotKnown(_OPEN)
            node, at = Node(node.value, node.letter, node.name, node.sign, node.place, node.left,
                            node.right, True), at + 1
        elif sign := self._match(line, at, _BEFORE, _ALONE):
            key, place, at = sign
            if place == _ALONE:
                node = Node(self.known[key, _ALONE].value, name=key)
            else:
                node, at = self._one(line, at, new)
                if not self._idle(key):  # («числа 50» is 50)
                    node = Node(sign=key, place=_BEFORE, left=node)
        elif token.kind == "num":
            node, at = Node(token.value), at + 1
        elif _is_letter(token):
            node, at = Node(letter=token.text), at + 1
        else:
            # («-3»: what is known between two may stand before one, and is then to be learnt so)
            between = self._match(line, at, _BETWEEN)
            key, at = (between[0], between[2]) if between else self._unknown(line, at)
            if not between and (at >= len(line) or line[at].key == _SHUT or self._match(
                    line, at, _BETWEEN)):
                self._note(new, key, _ALONE)
                node = Node(name=key)
            else:
                self._note(new, key, _BEFORE)
                node, at = self._one(line, at, new)
                node = Node(sign=key, place=_BEFORE, left=node)
        while at < len(line) and line[at].key != _SHUT:
            sign = self._match(line, at, _AFTER)
            if sign and not ((sign[0], _BETWEEN) in self.known and sign[2] < len(line)):
                key, at = sign[0], sign[2]
            elif new is not None and not self._starts(line, at) and not self._match(
                    line, at, _BETWEEN):
                key, end = self._unknown(line, at)
                if end < len(line) and line[end].key != _SHUT and not self._match(
                        line, end, _BETWEEN):
                    break  # it stands between two
                self._note(new, key, _AFTER)
                at = end
            else:
                break
            node = Node(sign=key, place=_AFTER, left=node)
        return node, at

    def _in_order(self, items: list) -> Node:
        """Signs of a line are done in the order the lesson settled."""
        items = list(items)
        while len(items) > 1:
            signs, at = items[1::2], 0
            while at + 1 < len(signs):
                goes = self.first.get((signs[at], signs[at + 1]))
                if goes is None:
                    raise Unsettled(signs[at], signs[at + 1])
                if goes == "left":
                    break
                at += 1
            left, sign, right = items[2 * at:2 * at + 3]
            items[2 * at:2 * at + 3] = [Node(sign=sign, place=_BETWEEN, left=left, right=right)]
        return items[0]

    # reckoning

    def worth(self, node: Node, given: Mapping[str, Fraction] | None = None,
              trying: Mapping | None = None) -> Fraction | None:
        if node.letter:
            return (given or {}).get(node.letter)
        if node.sign is None:
            if node.value is not None:
                return node.value
            sign = (trying or {}).get((node.name, _ALONE)) or self.known.get((node.name, _ALONE))
            return sign and sign.value
        sign = (trying or {}).get((node.sign, node.place)) or self.known[node.sign, node.place]
        left = self.worth(node.left, given, trying)
        if node.place == _OF_TWO:
            right = self.worth(node.right, given, trying)
            sides = (right, left) if sign.on_left else (left, right)
            found = None if None in sides else sign.way(*sides)
        elif node.place != _BETWEEN:
            found = sign(left)
        else:
            if trying is None and not self._shown_so(node):
                raise NotKnown(" ".join(node.sign))
            right = self.worth(node.right, given, trying)
            found = None if left is None or right is None else sign.way(left, right)
        return None if found is None or abs(found) > _HUGE else Fraction(found)

    def _shown_so(self, node: Node) -> bool:
        """«12 от 48» is no line of signs, though «20% от 50» is; and «50 - 10%» may be told of
        one thing or of another."""
        if node.right.place == _AFTER and not node.right.closed and (
                node.sign, node.right.sign) not in self.beside:
            return False
        return not node.sign[0].isalpha() or node.left.kind in self.left_of[node.sign] or (
            node.left.kind == "letter")

    # learning

    @classmethod
    def learn(cls, lines: Iterable[str]) -> Signs:
        self = cls()
        rows = []
        for line in lines:
            line = tokens(line)
            at = next((n for n, t in enumerate(line) if t.key == _SAME), None)
            if at:
                rows.append((line[:at], line[at + 1:]))
        given_up: set = set()
        for _ in rows:
            waiting: dict = defaultdict(list)
            for sides in rows:
                new: dict = {}
                try:
                    trees_ = tuple(self.tree(side, new) for side in sides)
                except NotKnown:
                    continue
                if len(new) == 1 and (what := next(iter(new))) not in given_up:
                    waiting[what].append(trees_)
            if not waiting:
                if not self._settle(rows):
                    break
                continue
            what = next(iter(waiting))
            if (sign := self._found(what, waiting[what])) is None:
                given_up.add(what)
            else:
                self.known[what] = sign
            self._settle(rows)
        self._settle(rows)
        self._learn_of_two(rows)
        for sides in rows:
            try:
                for side in sides:
                    self._look(self.tree(side))
            except NotKnown:
                continue
        return self

    def _found(self, what, lines) -> Sign | None:
        """What a new sign does, so that every line with it is true."""
        _, place = what

        def true(sign: Sign) -> bool:
            sides = [[self.worth(side, None, {what: sign}) for side in line] for line in lines]
            return all(a is not None and a == b for a, b in sides)

        if place == _ALONE:
            values = {v for line in lines for side in line
                      if (v := self.worth(side, None, {})) is not None}
            return next((s for v in values if true(s := Sign(place, value=v))), None)
        if place == _BETWEEN:
            fit = [s for w in SIGN_WAYS if true(s := Sign(place, w))] or [
                s for w in self.more if true(s := Sign(place, w))]
            return fit[0] if len(fit) == 1 else None
        if len(lines) < 2:
            return None  # one line would do with many a number
        return next((s for ways in (SIGN_WAYS, self.more) for other in range(_FAR + 1)
                     for w in ways for on_left in (False, True)
                     if true(s := Sign(place, w, Fraction(other), on_left))), None)

    def _learn_of_two(self, rows) -> None:
        """Lines of words, a number, words and a number: what the words do with the two."""
        shown: dict[tuple, list] = defaultdict(list)
        for left, right in rows:
            at = [n for n, t in enumerate(left) if t.kind == "num"]
            if len(at) != 2 or not at[0] or len(right) > 3:
                continue
            before = tuple(t.key for t in left[:at[0]] if t.key != _OPEN)
            between = tuple(t.key for t in left[at[0] + 1:at[1]] if t.key != _OPEN) or _SILENT
            if any(t.key in {_SHUT, "+", "-"} for t in left[:at[1]]):
                continue
            try:
                self.tree(left)
                continue  # (nothing new in it)
            except NotKnown:
                pass
            try:
                comes = self.worth(self.tree(right))
            except NotKnown:
                continue
            shown[before, between].append((left[at[0]].value, left[at[1]].value, comes))
        for key, cases in shown.items():
            fit = [Sign(_OF_TWO, w, on_left=turned) for w in MORE_WAYS for turned in (False, True)
                   if all(w(*((b, a) if turned else (a, b))) == c for a, b, c in cases)]
            # (either way round is the same for some)
            if len({id(sign.way) for sign in fit}) == 1 and len(cases) > 1:
                self.known[key, _OF_TWO] = fit[0]
        self.pairs = sorted((key for key, place in self.known if place == _OF_TWO),
                            key=lambda key: -len(key[0]))

    def _settle(self, rows) -> bool:
        """Of two signs in a row, which is done first."""
        found = False
        for side in (side for sides in rows for side in sides):
            if (pair := self._unsettled(side)) is None:
                continue
            fits = [goes for goes in ("left", "right") if self._true_with(rows, pair, goes)]
            if len(fits) == 1:
                self.first[pair], found = fits[0], True
            elif self._all_one(*pair):
                self.first[pair], found = "left", True
        return found

    def _all_one(self, one, other) -> bool:
        """Whether it never matters which of the two is done first («2 + 3 + 4»)."""
        if (one, _BETWEEN) not in self.known or (other, _BETWEEN) not in self.known:
            return False
        do, then = self.known[one, _BETWEEN].way, self.known[other, _BETWEEN].way
        for a, b, c in ((3, 2, 5), (7, 3, 2), (Fraction(1, 2), 4, 3), (6, 5, 1)):
            ab, bc = do(a, b), then(b, c)
            if None in (ab, bc) or then(ab, c) is None or then(ab, c) != do(a, bc):
                return False
        return True

    def _unsettled(self, line) -> tuple | None:
        try:
            self.tree(line)
        except Unsettled as why:
            return why.pair
        except NotKnown:
            return None
        return None

    def _true_with(self, rows, pair, goes: str) -> bool:
        lines = [sides for sides in rows if pair in map(self._unsettled, sides)]
        self.first[pair], seen = goes, 0
        try:
            for sides in lines:
                try:
                    one, two = (self.worth(self.tree(side), None, {}) for side in sides)
                except (NotKnown, KeyError):
                    continue  # it hangs on more than this
                if one is None or one != two:
                    return False
                seen += 1
        finally:
            del self.first[pair]
        return seen > 0

    def _look(self, node: Node) -> None:
        if node.place == _BETWEEN:
            self.left_of[node.sign].add(node.left.kind)
            if node.right.place == _AFTER:
                self.beside.add((node.sign, node.right.sign))
        for side in (node.left, node.right):
            if side is not None:
                self._look(side)

    # equations

    def solved(self, left: Node, right: Node) -> list[Fraction] | None:
        """Every number that the one letter of the two may be; ``None`` where that is not sure."""
        letters = {*left.letters, *right.letters}
        if len(letters) != 1:
            raise NotKnown(", ".join(sorted(letters)))
        letter = letters.pop()

        def part(x: Fraction) -> Fraction | None:
            """How far the sides are from one another."""
            one, two = self.worth(left, {letter: x}), self.worth(right, {letter: x})
            return None if one is None or two is None else one - two

        # The exact native signs select operations, not their spellings. A
        # finite set of equal differences cannot certify that a function is
        # affine, or that a candidate list contains every root.
        a, b = self._equation_poly(left, letter), self._equation_poly(right, letter)
        found = (polynomial.roots(difference) if a is not None and b is not None and
                 (difference := polynomial.add(a, b, subtract=True)) is not None else None)
        if found is None and len(left.letters) + len(right.letters) == 1:
            tree, end = (left, right) if left.letters else (right, left)
            found = None if (end := self.worth(end)) is None else self._gone_back(tree, {end})
        # A missing/unrepresentable native verification may be a partial
        # operation or its resource bound; do not silently discard a root and
        # claim the remaining subset is complete.
        return sorted(found) if found is not None and all(part(x) == 0 for x in found) else None

    def _equation_poly(self, node: Node, letter: str):
        """Exact normal form of the supported native affine/quadratic subset."""
        nodes = 0

        def visit(n):
            nonlocal nodes
            nodes += 1
            if nodes > 256 or not thinking.goes_on():
                return None
            if n.letter:
                return polynomial.VARIABLE if n.letter == letter else None
            if not n.letters:
                return polynomial.constant(self.worth(n))
            sign = self.known.get((n.sign, n.place))
            if sign is None or sign.way not in SIGN_WAYS:
                return None
            if n.place == _BETWEEN:
                if not self._shown_so(n):
                    return None
                a, b = visit(n.left), visit(n.right)
            else:
                a, b = visit(n.left), polynomial.constant(sign.other)
                if sign.on_left:
                    a, b = b, a
            if a is None or b is None:
                return None
            i = SIGN_WAYS.index(sign.way)
            if i < 2:
                return polynomial.add(a, b, subtract=i == 1)
            if i == 2:
                return polynomial.multiply(a, b)
            if i == 3:
                return polynomial.divide(a, b)
            if i == 4:
                return polynomial.power(a, b)
            return None  # variable-dependent root isn't a general polynomial

        return visit(node)

    def _gone_back(self, node: Node, ends: set[Fraction]) -> set[Fraction] | None:
        while not node.letter:
            sign = self.known[node.sign, node.place]
            if node.place == _BETWEEN:
                left = bool(node.left.letters)
                other, after = self.worth(node.right if left else node.left), (
                    node.left if left else node.right)
            else:
                left, other, after = not sign.on_left, sign.other, node.left
            if sign.way not in SIGN_WAYS or other is None or not thinking.goes_on():
                return None
            i = SIGN_WAYS.index(sign.way)
            # Establish a finite complete preimage *shape* from the registered
            # math operation, independent of the sampled inverse candidate.
            # +,- injective in either operand; * and / need nonzero fixed
            # other operand. Nonzero integral powers of the base have one or
            # the two opposite preimages; fixed-degree principal roots are
            # injective on their real domain. Variable exponent/degree and
            # degenerate zero cases are not certified here.
            symmetric = False
            if i in (2, 3) and not other:
                return None
            if i == 4:
                if not left or other != int(other) or not 0 < abs(other) <= 64:
                    return None
                symmetric = int(other) % 2 == 0
            if i == 5 and (not left or other != int(other) or not 0 < other <= 64):
                return None
            back = self.turns.back(sign.way, left)
            if back is None:
                return None
            before = set()
            for end in ends:
                one = back({"out": end, "other": other})
                if one is None:
                    return None
                possible = {one, -one} if symmetric else {one}
                valid = {x for x in possible if (sign.way(x, other) if left else sign.way(other, x)) == end}
                if not valid:
                    return None  # a failed branch cannot certify a partial list
                before.update(valid)
            ends = before
            node = after
        return ends


# --- how a number is written ---------------------------------------------------------------------


def told(value: Fraction, like: str = "") -> str:
    """As the turn writes its numbers: «4,25», «5/6»."""
    if value.denominator == 1:
        return str(value.numerator)
    if not re.search(r"\d\s*/\s*\d", like):
        point = "." if re.search(r"\d\.\d", like) else ","
        # The display policy allows at most six decimal places. There is no
        # need to search for, or approximate, a longer exact expansion.
        places = next((n for n in range(1, 7) if 10 ** n % value.denominator == 0), None)
        if places is not None:
            whole, part = divmod(abs(value.numerator) * 10 ** places // value.denominator,
                                 10 ** places)
            return f"{'-' if value < 0 else ''}{whole}{point}{part:0{places}d}"
    return f"{value.numerator}/{value.denominator}"


# --- what a turn asks ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Value:
    name: str
    said: str
    worth: Fraction | None
    start: int  # tokens
    end: int
    sides: tuple[Node, Node] | None = None  # an equation


@dataclass(frozen=True)
class Request:
    values: tuple[Value, ...]
    names: tuple[str, ...]
    given: Mapping[str, Fraction]
    said: Mapping[str, str]  # each name in signs
    words: tuple[tuple[str, str, bool], ...]  # lemma, sort, whether it stands in the question
    line: str


def _values(line: list[Token], text: str, known: Signs) -> list[Value]:
    found, at = [], 0
    while at < len(line):
        if line[at].text in _STOPS or not (
                known._starts(line, at) or known._match(line, at, _BEFORE) or (
                    line[at].kind == "word" and known._of_two(line, at))):
            at += 1
            continue
        end = at
        depth = 0
        while end < len(line) and (line[end].text not in _STOPS or (
                depth and line[end].text in ",;")):
            depth += {_OPEN: 1, _SHUT: -1}.get(line[end].key, 0)
            end += 1
        for stop in range(end, at, -1):
            if (one := _value(line[at:stop], known)) is not None:
                # («чисел 4»: just four)
                said = text[line[at + one[3]].start:line[stop - 1].end]
                if at + one[3] == stop - 1 and one[2] is None and (
                        line[stop - 1].text[0].isalpha()):
                    said = told(one[1], text)  # («трём» is written 3, «треть» 1/3)
                before = line[at - 1] if at else None
                place = before.key if before is not None and _sort(before) == "preposition" else ""
                found.append(Value(one[0] + place if one[0] in "n%" else one[0], said, one[1],
                                   at, stop, one[2]))
                at = stop
                break
        else:
            at += 1
    return found


def _value(line: Sequence[Token], known: Signs):
    """(«n» a number, «%» a part, «=» signs to be worked out; its worth; its two sides; how many
    words stand before it and change nothing)"""
    same = [n for n, t in enumerate(line) if t.key == _SAME]
    try:
        if len(same) == 1:
            sides = known.tree(line[:same[0]]), known.tree(line[same[0] + 1:])
            if not any(s.letters for s in sides) or any(
                    a.letter and not b.letters for a, b in (sides, sides[::-1])):
                return None  # («x = 5» tells)
            return "=", None, sides, 0
        if same:
            return None
        node = known.tree(line)
        if node.letters:
            return None
        worth = known.worth(node)
    except NotKnown:
        return None
    if worth is None:
        return None
    plain, idle = node, 0
    while (sign := known._match(line, idle, _BEFORE)) and known._idle(sign[0]):
        idle = sign[2]  # («числа 50»)
    if plain.kind == "number":
        return "n", worth, None, idle
    if plain.kind == "name" or plain.place == _AFTER and worth * _FAR == known.worth(
            plain.left) or plain.place == _BETWEEN and worth.denominator > 1 and {
            plain.left.kind, plain.right.kind} <= {"number", "name"} and known.known[
            plain.sign, _BETWEEN].way in (_DIVIDED, _TIMES) and "." not in str(plain.sign) and (
            plain.sign in {("/",), _SILENT}):
        return "%", worth, None, idle
    return "=", worth, None, idle


_TIMES = next(w for w in SIGN_WAYS if w(2, 3) == 6)
_DIVIDED = next(w for w in SIGN_WAYS if w(6, 2) == 3 and w(1, 2) == Fraction(1, 2))


def _sort(token: Token) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.structured_utterance import role

    if token.kind != "word" or token.sort:
        return token.sort or token.kind
    if role(token.text.casefold()) == "question" or role(token.key) == "question":
        return "question"
    best = DEFAULT_MORPHOLOGY.best(token.text.casefold())
    if best is not None and best.part_of_speech == "pronoun" and best.person == "third":
        return "letter"  # («она»: whatever was told of last)
    return "unknown" if best is None else best.part_of_speech or "unknown"


def heard(text: str, known: Signs) -> Request | None:
    line = tokens(text)
    values = _values(line, text, known)
    if not values:
        return None
    # The numeric reader may have resumed after an unsupported leading
    # operator. Solving the remaining equation would change its meaning.
    for v in values:
        if (v.sides and v.start and line[v.start - 1].kind == "sign"
                and known._match(line, v.start - 1, _BETWEEN)):
            return None
    inside = {n for v in values for n in range(v.start, v.end)}
    if any(t.kind == "num" and n not in inside or t.key in {_SAME, "<", ">", "≤", "≥", "≠"} and (
            n not in inside) for n, t in enumerate(line)):
        return None
    given: dict[str, Fraction] = {}
    said: dict[str, str] = {}
    gaps = [line[a.end:b.start] for a, b in itertools.pairwise(values)]
    if len(values) > 1 and all(v.name[0] in "n=" and v.sides is None for v in values) and all(
            len(gap) == 1 and gap[0].text in {",", "и", ";"} for gap in gaps):
        row = [v.worth for v in values]
        names = ("all", "many", "first", "last", "largest", "smallest", "middle")
        in_order, half = sorted(row), len(row) // 2
        middle = in_order[half] if len(row) % 2 else (in_order[half - 1] + in_order[half]) / 2
        given = dict(zip(names, map(Fraction, (
            sum(row), len(row), row[0], row[-1], max(row), min(row), middle)), strict=True))
        said = dict(zip(names, (
            "(" + " + ".join(v.said for v in values) + ")", str(len(row)), values[0].said,
            values[-1].said, told(max(row), text), told(min(row), text),
            told(middle, text)), strict=True))
        if len(row) > 2:  # (only of two is the one from the other)
            given.pop("first"), given.pop("last")
        else:
            for name in ("largest", "smallest", "middle"):
                given.pop(name)
        signature = ("row",)
    elif any(v.name == "=" for v in values):
        if len(values) > 1:
            return None
        signature = ("=",)
        given, said = {"=": values[0].worth}, {"=": values[0].said}
    else:
        for v in values:
            name = v.name
            while name in given:
                name += "'"
            given[name], said[name] = v.worth, v.said
        signature = tuple(sorted(given))
    letters = {x for v in values if v.sides for s in v.sides for x in s.letters}
    words: list = []
    last = max((n for n, t in enumerate(line[:-1]) if t.text in ".!;\n"), default=-1)
    taken = {v.start - 1 for v in values if v.name[1:]}
    for n, token in enumerate(line):
        if n in inside or n in taken or token.text in _STOPS or token.key in {"и", "-"}:
            continue
        if token.kind != "word":
            return None  # (a sign nobody taught)
        if _is_letter(token):
            if token.text not in letters:
                return None
            words.append(("·", "letter", n > last))
            continue
        unit = n - 1 in inside and not re.search(r"[аеёиоуыэюяa-z]", token.text.casefold())
        # («140 см»: what stands right by a number and cannot be said is a unit)
        words.append((token.text, "noun", n > last) if unit else (
            token.key, _sort(token), n > last))
    return Request(tuple(values), signature, given, said, (
        *words, *_told_apart(words, values, line)), text)


def _told_apart(words, values, line) -> list[tuple[str, str, bool]]:
    """What is asked of beside what was told: marks that must have been met in such requests."""
    told = {w for w, sort, asked in words if sort == "noun" and not asked}
    marks = []
    if told:  # («Сколько стоит |стул|?», and of a table was told)
        marks = [(f"new {w}", "mark", True) for w, sort, asked in words
                 if asked and sort == "noun" and w not in told]
    asked = [(w, sort) for w, sort, asked in words if asked]
    # («Сколько в саду |деревьев|?»: where they are is not asked)
    thing = next((w for (_, before), (w, sort) in itertools.pairwise(asked)
                  if sort == "noun" and before != "preposition"), None)
    like = {w for w, sort, asked in words if sort in {*_TELLING, "verb"} and not asked}
    done = set()  # the deeds a part was told of
    for v in values:
        if v.name == "%" and len(values) > 1 and v.end < len(line):
            of = line[v.end]
            # («3 литра. Треть |воды|»: litres are of something, and of what was not said yet)
            if _sort(of) == "noun" and sum(t.key == of.key for t in line) == 1 and not any(
                    w.name != "%" and w.end < len(line) and measures.is_measure(line[w.end].text)
                    for w in values):
                marks.append((_OF_ELSE, "mark", True))
        if v.name == "%":
            a = max((n for n in range(v.start) if line[n].text in _STOPS), default=-1)
            b = next((n for n in range(v.end, len(line)) if line[n].text in _STOPS), len(line))
            done |= {t.key for t in line[a + 1:b]}
    if any(w == _HOW_MANY for w, _ in asked):
        for (before, _), (w, sort) in itertools.pairwise(asked):
            if w in done and sort == "verb":
                marks.append((_NOT_OF if before == "не" else _SAID_OF, "mark", True))
                break
    if thing in done and not any(v.end < len(line) and line[v.end].key == thing for v in values):
        # («20% деревьев |яблони|. Сколько |яблонь|?»)
        marks.append((_KIND, "mark", True))
    if any(w in like for w, _ in asked):
        thing = None  # («10% марок старые. Сколько |старых| марок?», «Половину конфет |съели|.»)
    for v in values:  # («20% |деревьев| яблони. Сколько |деревьев|?»)
        if v.name == "%" and thing and v.end < len(line) and line[v.end].key == thing:
            marks.append((_WHOLE, "mark", True))
    return marks


@dataclass(frozen=True)
class Way_:
    """One way to put the numbers of a request together, and the words it goes with."""

    tree: Tree
    percent: bool
    met: Counter
    many: int
    signs: frozenset[str] = frozenset()  # what every request of it has and no other one («поровну»)
    tells: frozenset[str] = frozenset()  # what some of them have and no other one («осталось»)
    one_of: frozenset[str] = frozenset()  # («осталось», «не сгорело»): every request has one
    said: tuple[frozenset[str], ...] = ()  # the words of each request it was learnt from


@dataclass
class Lesson:
    signs: Signs
    ways: dict[tuple[str, ...], list[Way_]] = field(default_factory=dict)
    idle: dict[tuple[str, ...], tuple[Counter, int]] = field(default_factory=dict)

    def _mark_signs(self, sorts: Mapping[str, str]) -> None:
        def shape(way: Way_) -> str:
            return _shape(way.tree, plain=True)

        every = [(way, shape(way)) for ways in self.ways.values() for way in ways]
        for names, ways in self.ways.items():
            for n, way in enumerate(ways):
                others = {w for one, made in every if made != shape(way) for w in one.met} | {
                    w for w in self.idle.get(names, (Counter(), 0))[0]}
                if way.many >= _SHOWN:
                    own = {w: met for w, met in way.met.items() if met >= _SHOWN
                           and w not in others and sorts[w] != "letter" and (
                               sorts[w] != "noun" or names[0] == "row" and met == way.many)}
                    ways[n] = replace(way, tells=frozenset(own), signs=frozenset(
                        w for w, met in own.items() if met == way.many and sorts[w] != "mark"),
                        one_of=frozenset(own) if all(own.keys() & of for of in way.said)
                        else frozenset())

    def _always(self, percent: bool) -> set[str]:
        """The words that no request answered so was ever told without («процент»)."""
        every = [{w for w, met in way.met.items() if met >= way.many}
                 for ways in self.ways.values() for way in ways if way.percent == percent]
        return set.intersection(*every) if every else set()

    def way_of(self, request: Request) -> Way_ | None:
        words = {w for w, *_ in request.words}
        ways = [w for w in self.ways.get(request.names, ()) if w.signs <= words and (
            not w.one_of or w.one_of & words)]
        if not ways or _tells_more(request, ways):
            return None
        idle, times = self.idle.get(request.names, (Counter(), 0))
        met = [(w.met, w.many) for w in ways] + ([(idle, times)] if times else [])
        known = {w for of, _ in met for w in of}
        anywhere = {w: sum(of[w] / many for of, many in met) / len(met) for w in words & known}
        # (a mark or a telling word that such requests have is missed where it is not)
        telling = {_WHOLE}.union(*(w.tells for w in ways)) - {_SAID_OF}
        scores = [sum(math.log(of[w] / many + _MAY * anywhere[w]) for w in anywhere) + sum(
            math.log(1 - of[w] / many + _MAY) for w in of if w in telling and w not in words)
                  for of, many in met]
        best = max(range(len(met)), key=scores.__getitem__)
        told = [n for n, w in enumerate(ways) if w.tells & words]
        if len(told) == 1:
            best = told[0]
        elif best >= len(ways) or any(
                scores[best] - s < math.log(_SURE) for n, s in enumerate(scores) if n != best):
            return None
        way = ways[best]
        if way.percent and not self._always(True) <= words:
            return None  # («В минуте 60 секунд. В часе 60 минут.»: nobody asks what part)
        units = {t.key for v in request.values for t in tokens(request.line)[v.end:v.end + 1]}
        # (a doing or a small word that never stood in such a request may turn all of it)
        free = {"letter"} if request.names == ("=",) else {"noun", "letter", *_TELLING}
        if len(told) == 1:  # («поровну» and «осталось» tell what is asked, whatever was done)
            free = free | {"verb"}
        return way if all(w in way.met or sort in free or (
            sort == "unknown" and w in units)
                          for w, sort, _ in request.words) else None


def _shape(tree: Tree, plain: bool = False) -> str:
    """``plain``: whichever number is which, and whichever stands first where that is the same."""
    if tree.way is None:
        return re.sub(r"[а-яё']+", "", tree.name) if plain else tree.name
    sides = [_shape(tree.left, plain), _shape(tree.right, plain)]
    if plain and tree.way(2, 3) == tree.way(3, 2):
        sides.sort()
    return f"({sides[0]} {id(tree.way)} {sides[1]})"


_TELLING = frozenset({"adjective", "participle"})


def _tells_more(request: Request, ways) -> bool:
    """Something is told or asked that no request like it had: it may change what comes out."""
    known = {w for way in ways for w in way.met}
    here = {place: {w for w, _, asked in request.words if asked == place} for place in (
        True, False)}
    line = tokens(request.line)
    for word, sort, _ in request.words:
        if word in known:
            continue
        if sort in _TELLING and not (word in here[True] and word in here[False]):
            return True  # («остальные», «две другие»)
    for v in request.values:
        before = line[v.start - 1] if v.start else None
        if v.name == "%" and before is not None and _sort(before) == "noun" and (
                before.key not in known):
            return True  # («налог 13%»)
    return False


def learn(signs: Signs, cases: Iterable[tuple[str, str]]) -> Lesson:
    """``cases``: (a request, its answer or ``-``)."""
    self = Lesson(signs)
    groups: dict[tuple, list] = defaultdict(list)
    for asked, answer in cases:
        if (request := heard(asked, signs)) is None:
            continue
        if answer == NOTHING:
            groups[request.names].append((request, None, False))
            continue
        try:
            worth = signs.worth(signs.tree(tokens(answer)))
        except NotKnown:
            continue
        groups[request.names].append((request, worth, "%" in answer))
    for names, shown in groups.items():
        idle = [r for r, worth, _ in shown if worth is None]
        if idle:
            self.idle[names] = Counter(w for r in idle for w in {w for w, *_ in r.words}), len(idle)
        left = [case for case in shown if case[1] is not None]
        places = tuple(dict.fromkeys(n for r, *_ in left for n in r.given))
        made = _made_of(places, names)
        while left:
            best = max(made, key=lambda t: sum(_gives(t, r, signs) == w for r, w, _ in left),
                       default=None)
            fit = [case for case in left if best is not None and _gives(
                best, case[0], signs) == case[1]]
            if len(fit) < 2:
                break  # one request would do with many a way
            self.ways.setdefault(names, []).append(Way_(
                best, fit[0][2], Counter(w for r, *_ in fit for w in {w for w, *_ in r.words}),
                len(fit), said=tuple(frozenset(w for w, *_ in r.words) for r, *_ in fit)))
            left = [case for case in left if case not in fit]
    self._mark_signs({w: sort for shown in groups.values() for r, *_ in shown
                      for w, sort, _ in r.words})
    return self


@lru_cache(maxsize=64)
def _made_of(places: tuple[str, ...], names: tuple[str, ...]) -> tuple[Tree, ...]:
    """Every way to put these together, the simplest first, each once."""
    if names == ("=",):
        return (Tree("="),)
    row = names[0] == "row"
    if not row and len(places) > 3:
        return ()
    kept: dict[tuple, Tree] = {}
    probes = [dict(zip((*places, "one"), (*map(Fraction, some), Fraction(1)), strict=True))
              for some in ((7, 3, 11, 13, 17, 19, 23)[:len(places)], ("5/3", 8, "2/7", 9, 4, 23, 31)[
                  :len(places)])]
    for size in range(1, (2 if row else 3) + 1):
        for tree in trees((*(() if row else ("one",)), *places), size, ASKED_WAYS):
            if not row and not set(places) <= set(tree.names):
                continue  # every number told is there for something
            gives = tuple(_worked(tree, given) for given in probes)
            if None not in gives:
                kept.setdefault(gives, tree)
    return tuple(kept.values())


def _worked(tree: Tree, given: Mapping[str, Fraction]) -> Fraction | None:
    if tree.way is None:
        return given.get(tree.name)
    left, right = _worked(tree.left, given), _worked(tree.right, given)
    return None if left is None or right is None else tree.way(left, right)


def _gives(tree: Tree, request: Request, signs: Signs) -> Fraction | None:
    sides = request.values[0].sides
    if sides is not None:
        found = signs.solved(*sides) if len({*sides[0].letters, *sides[1].letters}) == 1 else None
        return found[0] if found and len(found) == 1 else None
    return _worked(tree, {**request.given, "one": Fraction(1)})


# --- answering -----------------------------------------------------------------------------------


def lesson() -> Lesson | None:
    paths = [_LESSONS / "shares_signs.txt", _LESSONS / "shares_asked.txt"]
    try:
        return _learnt(*paths, *(p.stat().st_mtime_ns for p in paths))
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(signs: Path, asked: Path, *_changed: int) -> Lesson:
    def lines(path: Path) -> list[str]:
        return [line for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]

    return learn(Signs.learn(lines(signs)),
                 [tuple(line.rsplit("|", 1)) for line in lines(asked) if "|" in line])


def answered(text: str, before: Sequence[str] = ()) -> str | None:
    """What is asked of the numbers in the turn, in signs. ``before``: what the same person told
    before it, the oldest first; it is looked at where the turn asks and has too few numbers."""
    if (known := lesson()) is None:
        return None
    text = _plain(text)
    if not (re.search(r"\d", text) or "?" in text):
        return None
    for back in range(0, 4):
        if back > len(before) or back and ("?" not in text or "?" in before[-back]):
            break
        whole = " ".join([*(_closed(_plain(b)) for b in before[len(before) - back:]), text])
        whole, names = _by_letters(whole, known.signs)
        if (request := heard(whole, known.signs)) is not None and (
                said := _said(request, known)) is not None:
            return _LETTER.sub(lambda x, names=names: names.get(x[0], x[0]), said)
    return None


_LETTER = re.compile(r"(?<![^\W\d_])[a-z](?![^\W\d_])")


def _by_letters(text: str, known: Signs) -> tuple[str, dict[str, str]]:
    """«2 * яблоко = 8»: whatever the unknown is called, it is a letter to what follows."""
    marks = "|".join(re.escape(key[0]) for key, place in known.known
                     if place == _BETWEEN and len(key) == 1 and key[0] and not key[0].isalnum())
    names: list[str] = []
    for line in re.split(r"[.,;?!\n](?!\d)", text) if _SAME in text else ():
        for word in re.finditer(r"[^\W\d_²³]{2,}", line) if _SAME in line else ():
            # (right by a sign, and not by a bracket alone: «если (4 - x) = 2»)
            if (re.search(rf"(?:{marks}|=)\s*\(*\s*$", line[:word.start()]) or re.match(
                    rf"\s*(?:{marks}|=)", line[word.end():])) and word[0] not in names:
                names.append(word[0])
    free = [c for c in "xyzuvwpqrstkmn" if not re.search(rf"(?<![^\W\d_]){c}(?![^\W\d_])", text)]
    if not names or len(names) > len(free) or any(
            tuple([_lemma(name)]) in {key[:1] for key, _ in known.known} or _counted(name)
            is not None for name in names):
        return text, {}
    letters = {_lemma(name): c for name, c in zip(names, free, strict=False)}
    said = {letters[_lemma(name)]: name for name in reversed(names)}
    return re.sub(r"[^\W\d_²³]{2,}", lambda w: letters.get(_lemma(w[0]), w[0]), text), said


def _closed(line: str) -> str:
    return line if line.rstrip().endswith((".", "!")) else f"{line.rstrip()}."


_LOOKS = str.maketrans("ABCEHKMOPTXaceopxy", "АВСЕНКМОРТХасеорху")


def _plain(text: str) -> str:
    from debilgi.language.same_marks import same_marks

    text = same_marks(text).replace("\u00ad", "").strip()
    # («Hайдите» with a foreign letter that looks the same)
    text = re.sub(r"[^\W\d_]{4,}", lambda m: m[0].translate(_LOOKS) if len(
        re.findall(r"[а-яё]", m[0], re.IGNORECASE)) > len(m[0]) / 2 else m[0], text)
    # the same written otherwise: «1 1/2» is one and a half, «3/4 : 1/2» parts a part by another,
    # «|x|» are brackets with a name
    text = re.sub(r"(?<![\d/.,^])(\d+) (\d+)/(\d+)(?![\d/])", lambda m: (
        f"({m[1]} + {m[2]}/{m[3]})" if int(m[2]) < int(m[3]) else m[0]), text)
    text = re.sub(r"(\d+/\d+) *[:÷] *(?=[\d(])", r"(\1) / ", text)
    text = re.sub(r"(?<=[\d)]) +: +(?=[\d(])", " / ", text)
    text = re.sub(r"(?<=\) / )(\d+/\d+)", r"(\1)", text)
    # («0,2(3)» is 0,2333…: what stands in brackets goes on for ever)
    text = re.sub(r"(?<![\d,.])(\d+)[.,](\d*)\((\d+)\)", _for_ever, text)
    text = re.sub(r"\|([^|\n]+)\|", r"модуль (\1)", text)
    text = re.sub(r"\s*=\s*\?", "?", text)  # («17 mod 5 = ?»)
    return re.sub(r"(?<=[a-z])_(?=\d|\()", "", text)


def _for_ever(told: re.Match) -> str:
    whole = Fraction(int(told[1] + told[2] + told[3]) - int(told[1] + told[2]),
                     10 ** len(told[2]) * (10 ** len(told[3]) - 1))
    return f"({whole.numerator}/{whole.denominator})"


def _said(request: Request, known: Lesson) -> str | None:
    one = request.values[0]
    bare = not request.words and len(request.values) == 1
    if bare and one.sides is None:
        if one.name != "=" or not re.search(r"[^\W\d_]{3}", one.said) and _may_be_no_sum(
                one.said):
            return None  # («777-55-77»: a telephone)
    elif not bare:
        if not (way := known.way_of(request)):
            return None
        if "?" not in request.line and not _bids(request):
            return None
    try:
        if one.sides is not None:
            found = known.signs.solved(*one.sides)
            letter = next(iter({*one.sides[0].letters, *one.sides[1].letters}))
            return " или ".join(f"{letter} = {told(x, one.said)}" for x in found) if found else None
        if bare or request.names == ("=",):
            return f"{one.said} = {told(one.worth, one.said)}"
        worth = _worked(way.tree, {**request.given, "one": Fraction(1)})
    except NotKnown:
        return None
    if worth is None:
        return None
    if way.percent:
        part = known.signs.known.get((("%",), _AFTER))
        answer = told(worth / part(Fraction(1))) + "%"
    else:
        answer = told(worth, request.line)
    written = _written(way.tree, request, known.signs)
    return answer if written == answer else f"{written} = {answer}"


def _may_be_no_sum(said: str) -> bool:
    """«5-10», «3/4», «12:30»: a stretch, a date, a time."""
    return not re.search(r"[*^√²³×·+(]|\d\s+[-–−:/]\s+\d", said) or len(
        re.findall(r"\d+", said)) < 3 and not re.search(r"[*^√²³×·+(]", said)


def _bids(request: Request) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    # («Число 21 составляет 30% числа. |Найдите| это число.»: the last sentence bids)
    last = re.split(r"(?<=[.!?])\s+(?=[^\W\d_])", request.line.strip())[-1]
    first = next((t for t in tokens(last) if t.kind == "word"), None)
    return first is not None and any(
        r.part_of_speech == "verb" and (r.mood == "imperative" or "INFN" in r.grammemes)
        for r in DEFAULT_MORPHOLOGY.parse_word(first.text.casefold()))


def _written(tree: Tree, request: Request, signs: Signs, inner: bool = False) -> str:
    if tree.way is None:
        return "1" if tree.name == "one" else request.said[tree.name]
    sign = next(key[0] for (key, place), s in signs.known.items()
                if place == _BETWEEN and s.way is tree.way and not key[0].isalpha() and key[0])
    said = f" {sign} ".join(_written(t, request, signs, True) for t in (tree.left, tree.right))
    return f"({said})" if inner else said
