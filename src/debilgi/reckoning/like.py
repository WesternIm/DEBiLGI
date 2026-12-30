"""What a formula is like over the whole line of numbers («область значений y = 2 - 7sin x»).

Only what can be seen by trying numbers is given: where it is anything at all, where it turns, what
it comes to at the ends, after what step all is the same again. Which of these is asked of
(«область определения», «наибольшее значение на отрезке») is learnt from a lesson (``like.txt``),
and no kind of formula has a rule of its own.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import both, holds, shares, smooth
from debilgi.reckoning.holds import RELATIONS, Found, One, Piece
from debilgi.reckoning.shares import NotKnown

_WRONG = (ValueError, ZeroDivisionError, OverflowError, TypeError)
_ANY = (True, True, True)
_TINY = 1e-7
_NOTHING = 1e15
Side = Callable[[float], float]


@dataclass(frozen=True)
class Seen:
    """How much it is at a place, and whether it is ever just that much."""

    much: float
    reached: bool
    at: float
    turn: int = 0  # (1 where it goes up to it and then down, -1 the other way round)


@dataclass(frozen=True)
class Like:
    of: Side
    letter: str
    within: tuple[One, ...] = ()  # (only there is it asked of)
    under: tuple[Side, ...] = ()  # what is divided by in it

    @cached_property
    def where(self) -> Found:
        made = holds.found((One(self.of, self.of, _ANY), *self.within), [
            One(side, lambda x: 0.0, _ANY) for side in (self.of, *self.under)])
        if made is None:
            raise NotKnown("where it is anything")
        return Found(tuple(dataclasses.replace(
            p, with_low=p.with_low and not (p.low < p.high and self._runs_off(p.low, 1)),
            with_high=p.with_high and not (p.low < p.high and self._runs_off(p.high, -1)))
            for p in made.pieces), made.step)

    def _runs_off(self, x: float, side: int) -> bool:
        """Coming nearer to the place it goes on as fast or faster: it is nothing there, though the
        machine, which has the place only nearly, reckons something."""
        row = [self._worth(x + side * 10.0 ** -n * max(1.0, abs(x))) for n in range(3, 9)]
        if None in row:
            return False
        moves = [abs(b - a) for a, b in itertools.pairwise(row)]
        return moves[-1] > 1e-6 and all(b > 0.9 * a for a, b in itertools.pairwise(moves))

    def _worth(self, x: float) -> float | None:
        try:
            much = self.of(x)
        except _WRONG:
            return None
        return None if isinstance(much, complex) or not math.isfinite(much) else much

    @cached_property
    def pieces(self) -> list[tuple[Piece, list[Seen]]]:
        """Each piece of where it is anything, with its two ends and its turns between, in order."""
        return [(p, self._row(p)) for p in self.where.pieces if p.low < p.high]

    def _end(self, piece: Piece, low: bool) -> Seen | None:
        x, held = (piece.low, piece.with_low) if low else (piece.high, piece.with_high)
        side = 1 if low else -1
        if abs(x) != math.inf:
            if held and (much := self._worth(x)) is not None:
                return Seen(much, True, x)
            row = [self._worth(x + side * 10.0 ** -n) for n in range(2, 13)]
            said = smooth.comes_to(self.of, x, (side,))
        else:
            row = [self._worth(math.copysign(1.4 ** n, x)) for n in range(1, 85)]
            said = smooth.comes_to(self.of, "∞" if x > 0 else "-∞")
        if said is not None:
            return Seen(said, False, x)
        row = [v for v in row if v is not None]
        moves = [b - a for a, b in itertools.pairwise(row)]
        if len(moves) > 3 and (all(m > 0 for m in moves[2:]) or all(m < 0 for m in moves[2:])) and (
                abs(moves[-1]) > 0.5 * abs(moves[2])):
            return Seen(math.copysign(math.inf, moves[-1]), False, x)
        return None  # (it goes up and down for ever, and has shown all it can be before that)

    def _row(self, piece: Piece) -> list[Seen]:
        low, high = max(piece.low, -holds._FAR), min(piece.high, holds._FAR)
        tried = [x for x in holds._tried() if piece.low < x < piece.high]
        if low < high:
            tried += [low + (high - low) * (n + 0.4871) / 900 for n in range(900)]
        row = [(x, v) for x in sorted(tried) if (v := self._worth(x)) is not None]
        turns = []
        for (a, u), (x, v), (b, w) in zip(row, row[1:], row[2:], strict=False):
            up = v >= u and v >= w
            if max(abs(v - u), abs(v - w)) > 1e-11 * max(1.0, abs(v)) and (
                    up or v <= u and v <= w):
                at = self._sharp(a, b, 1 if up else -1)
                if at is not None and (much := self._worth(at)) is not None and (
                        not turns or abs(turns[-1].at - at) > _TINY):
                    turns.append(Seen(much, True, at, 1 if up else -1))
        ends = self._end(piece, True), self._end(piece, False)
        if None in ends and not turns:
            raise NotKnown("what it comes to")
        return [s for s in (ends[0], *turns, ends[1]) if s is not None]

    def _sharp(self, a: float, b: float, up: int) -> float | None:
        for _ in range(80):
            c, d = a + (b - a) * 0.382, a + (b - a) * 0.618
            p, q = self._worth(c), self._worth(d)
            if p is None or q is None:
                return None
            a, b = (a, d) if up * p > up * q else (c, b)
        x = (a + b) / 2
        for off in (7, 6, 5, 4):  # (where it turns it is flat, so the place is only half as sharp)
            known = smooth.recognised(round(x, off))
            if known is not None and abs((y := smooth.worth(known, 0.0)) - x) < 1e-6 and (
                    up * ((self._worth(y) or -up * math.inf) - (self._worth(x) or 0.0)) > -1e-12):
                return y
        return x

    @cached_property
    def seen(self) -> list[Seen]:
        out = [s for _, row in self.pieces for s in row]
        out += [Seen(v, True, p.low) for p in self.where.pieces if p.low == p.high and (
            v := self._worth(p.low)) is not None]
        if not out:
            raise NotKnown("nothing was seen")
        return out

    def most(self, up: int) -> Seen:
        best = max(self.seen, key=lambda s: (up * s.much, s.reached))
        near = [s for s in self.seen if s.reached and abs(s.much - best.much) <= 1e-9 * max(
            1.0, abs(best.much))] if math.isfinite(best.much) else []
        return near[0] if near else best

    def worths(self) -> Found:
        """All that it can be: on a piece with no break, everything between its least and most."""
        parts = []
        for _, row in self.pieces:
            one = Like(self.of, self.letter)
            one.__dict__["seen"] = row
            low, high = one.most(-1), one.most(1)
            parts.append(Piece(low.much, high.much, low.reached, high.reached))
        parts += [Piece(s.much, s.much, True, True) for p in self.where.pieces if p.low == p.high
                  for s in self.seen if s.at == p.low]
        out: list[Piece] = []
        for p in sorted(parts, key=lambda p: (p.low, not p.with_low)):
            if out and (p.low < out[-1].high - _TINY or abs(p.low - out[-1].high) <= _TINY and (
                    p.with_low or out[-1].with_high)):
                last = out[-1]
                far = p if p.high > last.high + _TINY else last
                out[-1] = Piece(last.low, far.high, last.with_low, far.with_high or abs(
                    p.high - last.high) <= _TINY and (p.with_high or last.with_high))
            else:
                out.append(p)
        return Found(tuple(out))

    def moving(self, up: int) -> Found:
        """Where it grows (or falls)."""
        out: list[Piece] = []
        for piece, row in self.pieces:
            if self._end(piece, True) is None or self._end(piece, False) is None:
                raise NotKnown("it turns for ever")
            for a, b in itertools.pairwise(row):
                if up * (b.much - a.much) > 0:
                    out.append(Piece(a.at, b.at, a.reached, b.reached))
        return Found(tuple(out), self.where.step)

    def turns(self, *ups: int) -> list[Seen]:
        """The places where it turns, from the left to the right."""
        for piece, _ in self.pieces:
            if self._end(piece, True) is None or self._end(piece, False) is None:
                raise NotKnown("it turns for ever")
        out = sorted((s for s in self.seen if s.turn in ups), key=lambda s: s.at)
        if not out:
            raise NotKnown("it never turns")
        return out

    def zeros(self) -> Found:
        made = holds.found((One(self.of, lambda x: 0.0, RELATIONS["="]), *self.within))
        if made is None:
            raise NotKnown("where it is nothing")
        return made

    def again(self) -> float:
        """The least step after which all is the same."""
        tried = [x for x in (0.3137 + 0.7219 * n for n in range(-9, 10))]
        for parts in sorted({a / b for a in range(1, 25) for b in range(1, 13)}):
            step = parts * math.pi
            pairs = [(self._worth(x), self._worth(x + step)) for x in tried]
            if sum(None not in p for p in pairs) > 4 and all(
                    p == (None, None) or None not in p and abs(p[0] - p[1]) < 1e-8 * max(
                        1.0, abs(p[0])) for p in pairs):
                if len({round(p[0], 6) for p in pairs if p[0] is not None}) > 1:
                    return step
        raise NotKnown("never the same again")


# --- what is asked -------------------------------------------------------------------------------


def _much(seen: Seen) -> str:
    if not seen.reached or not math.isfinite(seen.much):
        raise NotKnown("it only comes near to it")
    return holds._said(seen.much, True)


def _at(row: Sequence[Seen], letter: str) -> str:
    return " или ".join(holds._is(letter, s.at) for s in row)


ASKS: dict[str, Callable[[Like], str]] = {
    "where": lambda f: holds._all(f.where, f.letter),
    "worths": lambda f: holds._all(f.worths(), f.letter),
    "greatest": lambda f: _much(f.most(1)),
    "least": lambda f: _much(f.most(-1)),
    "tops": lambda f: _at(f.turns(1), f.letter),
    "bottoms": lambda f: _at(f.turns(-1), f.letter),
    "turns": lambda f: _at(f.turns(1, -1), f.letter),
    "how much at turns": lambda f: "; ".join(
        f"{'максимум' if s.turn > 0 else 'минимум'} {_much(s)} при {holds._is(f.letter, s.at)}" for s in f.turns(1, -1)),
    "grows": lambda f: holds._all(f.moving(1), f.letter),
    "falls": lambda f: holds._all(f.moving(-1), f.letter),
    "again": lambda f: holds._said(f.again()),
    "nothing": lambda f: holds._all(f.zeros(), f.letter),
}


# --- what stands in the turn ----------------------------------------------------------------------

_NUMBER = r"[-−–]?\s*[()\dπ,./√^*]+|[-−–]?\s*(?:∞|бесконечность)"
_STRETCH = re.compile(rf"([\[(])\s*({_NUMBER})\s*;\s*({_NUMBER})\s*([\])])")
_NAMED = re.compile(r"(?:^|(?<=\s))(?:[a-zA-Z]\s*\(\s*([a-zхα])\s*\)|[yу])\s*=\s*(.+)$")


def _of(text: str) -> tuple[frozenset[str], Like] | None:
    """The words, and the formula they ask of."""
    names = smooth.names()
    stretch = []

    def kept(met):
        stretch.append(met.groups())
        return " "

    text = _STRETCH.sub(kept, text.replace("−", "-").replace("–", "-"))
    words, lines = holds._apart(text)
    named = [m for line in lines if (m := _NAMED.search(line))]
    more = [line for line in lines if not _NAMED.search(line)]
    if len(named) != 1 or len(stretch) > 1 or not all(holds._SIGN.search(x) for x in more):
        return None
    how = holds._spelled(named[0][2])
    if holds._SIGN.search(how):
        return None
    letters = holds._letters([how]) - {"y", "у"}
    if len(letters) != 1 or named[0][1] and named[0][1] not in letters:
        return None
    letter = letters.pop()
    within = []
    for opens, low, high, closes in stretch:
        for end, sign in ((low, ">" if opens == "(" else "≥"), (high, "<" if closes == ")" else "≤")):
            if "∞" not in end and "б" not in end:
                at = holds._read(end, letter)(0.0)
                within.append(One(lambda x: x, lambda x, at=at: at, RELATIONS[sign]))
    if more:
        told, other = holds._relations(more)
        if other != letter:
            return None
        within += told
    under: list[Side] = []
    side = holds._read(both.times_between(how, (letter,), tuple(names)), letter, under)

    def of(x: float) -> float:
        if abs(much := side(x)) > _NOTHING:  # («tg» of a right angle, as the machine reckons)
            raise OverflowError
        return much

    return holds._lemmas(words), Like(of, letter, tuple(within), tuple(under))


def lesson_path() -> Path:
    return shares._LESSONS / "like.txt"


def lesson() -> dict[frozenset[str], str]:
    try:
        return _learnt(lesson_path(), lesson_path().stat().st_mtime_ns)
    except OSError:
        return {}


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> dict[frozenset[str], str]:
    fits: dict[frozenset[str], set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        asked, _, said = line.rpartition(" | ")
        if line[:1] == "#" or not asked or (parts := _of(asked)) is None:
            continue
        true = set(_that_say(parts[1], said.strip()))
        fits[parts[0]] = fits.get(parts[0], true) & true
    return {words: next(iter(names)) for words, names in fits.items() if len(names) == 1}


def _that_say(what: Like, said: str) -> Iterable[str]:
    for name, ask in ASKS.items():
        try:
            if ask(what) == said:
                yield name
        except (NotKnown, *_WRONG):
            continue


def answered(text: str) -> str | None:
    if "=" not in text or not re.search(r"[а-яё]{3}", text.casefold()):
        return None
    try:
        if (parts := _of(text)) is None:
            return None
        words, known = parts[0], lesson()
        # (a word never met here may ask for something else)
        asks: Sequence[frozenset[str]] = [told for told in known if told <= words]
        if not asks or not words <= frozenset(w for told in known for w in told):
            return None
        most = max(map(len, asks))
        names = {known[told] for told in asks if len(told) == most}
        return ASKS[names.pop()](parts[1]) if len(names) == 1 else None
    except (NotKnown, *_WRONG, RecursionError):
        return None


__all__ = ["ASKS", "Like", "answered", "lesson"]
