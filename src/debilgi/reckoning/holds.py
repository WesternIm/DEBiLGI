"""For which numbers a line of signs is true («x^2 + 2x - 8 > 0», «ln x = 2», «5 ≤ 3x + 2 ≤ 14»).

No way of solving is written here for any kind of line. Whether it is true can only change where its
two sides meet, or where one of them stops being anything; such places are looked for along the
whole line of numbers, and between two of them it is enough to try one number. Where they go on for
ever, as with sin, the step after which all is the same again is looked for. What is asked of the
numbers found («сколько целых решений», «сумма корней») is learnt from a lesson (``holds.txt``).
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import both, shares, smooth
from debilgi.reckoning.shares import NotKnown

RELATIONS = {"<": (False, True, False), ">": (False, False, True), "≤": (True, True, False),
             "≥": (True, False, True), "=": (True, False, False)}  # (same, less, more)
_SPELLED = {"<=": "≤", ">=": "≥", "⩽": "≤", "⩾": "≥", "=<": "≤", "=>": "≥"}
_FAR = 64.0  # so far it is looked at closely
_TINY = 1e-9
_WRONG = (ValueError, ZeroDivisionError, OverflowError, TypeError)
Side = Callable[[float], float]


# --- one side, as it stands (nothing is made shorter: «x²/x» is nothing at 0) ---------------------


def _side(node: shares.Node, letter: str | tuple[str, ...], deeds: dict,
          under: list[Side] | None = None) -> Side:
    """``letter``: of several, each has its place in what is put in. ``under``: here all that is
    divided by is put down."""
    if node.letter:
        if isinstance(letter, tuple) and node.letter in letter:
            at = letter.index(node.letter)
            return lambda x: x[at]
        if node.letter == letter:
            return lambda x: x
        if node.letter == "e":
            return lambda x: math.e
        raise NotKnown(node.letter)
    if node.sign is None:
        if node.name == ("π",):
            return lambda x: math.pi
        if node.value is None:
            raise NotKnown(str(node.name))
        value = float(node.value)
        return lambda x: value
    left = _side(node.left, letter, deeds, under)
    if node.place == "before" and node.sign in deeds:
        do = smooth._DEEDS[deeds[node.sign]]
        return lambda x: do(left(x))
    sign = shares.lesson().signs.known.get((node.sign, node.place))
    if sign is None or sign.way not in shares.SIGN_WAYS:
        raise NotKnown(str(node.sign))
    if node.place == "between":
        one, two = left, _side(node.right, letter, deeds, under)
    else:
        always = float(sign.other)
        one, two = left, lambda x: always
        if sign.on_left:
            one, two = two, one
    i = shares.SIGN_WAYS.index(sign.way)
    if i > 5:
        raise NotKnown(str(node.sign))
    if i == 3 and under is not None:
        under.append(two)
    return (lambda x: one(x) + two(x), lambda x: one(x) - two(x), lambda x: one(x) * two(x),
            lambda x: one(x) / two(x), lambda x: _raised(one(x), two(x)),
            lambda x: _raised(one(x), 1 / two(x)))[i]


def _raised(a: float, b: float) -> float:
    if -_TINY < a < 0 and b != int(b):
        a = 0.0  # (nothing, but for how the machine reckons)
    if a < 0 and b != int(b):
        raise ValueError("no such root")
    return a ** (int(b) if b == int(b) and abs(b) < 1e6 else b)


_LOG = re.compile(r"(?<![^\W\d_])log\s*_?\s*(\([^()]*\)|\d+(?:[.,]\d+)?|[a-zх])\s*"
                  r"(?:\^\s*(\d+)\s*)?")


def _spelled(text: str) -> str:
    """The same line written with what is known: a log of any base by ln, |x| by a root."""
    text = shares._plain(text) if "|" not in text else text.replace("\u00ad", "")
    while (met := _LOG.search(text)) is not None:
        at, depth = met.end(), 0
        if text[at:at + 1] == "(":
            to = at
            while to < len(text):
                depth += {"(": 1, ")": -1}.get(text[to], 0)
                to += 1
                if not depth:
                    break
        else:
            to = at + len((smooth._BARE.match(text, at) or [""])[0].rstrip())
        inner = text[at:to]
        if not inner.strip():
            raise NotKnown("a log of nothing")
        put = f"((ln({_spelled(inner)}))/(ln({met[1]})))" + (f"^{met[2]}" if met[2] else "")
        text = text[:met.start()] + put + text[to:]
    text = re.sub(r"(?<=[\d)])\s*(?=√)", "*", text)
    return re.sub(r"\|([^|]+)\|", r"(√(((\1))^2))", text)


def _read(text: str, letter: str | tuple[str, ...], under: list[Side] | None = None) -> Side:
    known = smooth.names()
    line = shares.tokens(smooth.bracketed(text, known))
    line = [shares.replace(t, key=t.text.casefold()) if t.text in known else t for t in line]
    if not line:
        raise NotKnown("nothing there")
    node = smooth._signs(tuple(sorted(known))).tree(line)
    return _side(node, letter, {(n.casefold(),): d for n, d in known.items()}, under)


# --- where it changes -----------------------------------------------------------------------------


@dataclass(frozen=True)
class One:
    left: Side
    right: Side
    fits: tuple[bool, bool, bool]

    def by(self, x: float) -> float | None:
        """How much more the left is; nothing where one of them is not anything."""
        try:
            much = self.left(x) - self.right(x)
        except _WRONG:
            return None
        return None if isinstance(much, complex) or not math.isfinite(much) else much

    def beyond(self, x: float) -> bool:
        """Too big or too small there for the machine to tell the sides apart («9^x» far away)."""
        try:
            return abs(self.left(x)) + abs(self.right(x)) < 1e-30
        except OverflowError:
            return True
        except _WRONG:
            return False

    def same(self, x: float) -> bool:
        try:
            a, b = self.left(x), self.right(x)
        except _WRONG:
            return False
        return abs(a - b) <= 1e-8 * max(1.0, min(abs(a), abs(b)))

    def true(self, x: float, at_a_place: bool = False) -> bool:
        if (much := self.by(x)) is None:
            return False
        return self.fits[0] if not much or at_a_place and self.same(x) else self.fits[
            1] if much < 0 else self.fits[2]


@lru_cache(maxsize=1)
def _tried() -> tuple[float, ...]:
    near = [-_FAR + 0.0137 + n / 48 for n in range(int(2 * _FAR * 48))]
    far = [_FAR * 1.07 ** n for n in range(1, 140)]
    return (*(-x for x in reversed(far)), *near, *far)


def _kind(much: float | None) -> int:
    return 2 if much is None else (much > 0) - (much < 0)


def _changes(one: One) -> list[float]:
    places, row, tried = [], [], _tried()
    middle = len(tried) // 2
    for way in (range(middle, -1, -1), range(middle + 1, len(tried))):
        last, met = None, []
        for i in way:
            if not one.beyond(tried[i]) or not met and i in {middle, middle + 1}:
                last = one.by(tried[i])
            met.append((tried[i], last))  # (so far away it goes on as it went)
        row = [*reversed(met), *row] if way.step < 0 else [*row, *met]
    for (a, u), (b, v) in itertools.pairwise(row):
        if _kind(u) != _kind(v):
            kind = _kind(u)
            for _ in range(90):
                middle = (a + b) / 2
                if middle in {a, b}:
                    break
                if _kind(one.by(middle)) == kind or one.beyond(middle):
                    a = middle
                else:
                    b = middle
            places.append(b if _kind(u) == 2 else a)
    for (a, u), (x, v), (b, w) in zip(row, row[1:], row[2:], strict=False):
        if None in {u, v, w} or not (abs(v) <= abs(u) and abs(v) <= abs(w)) or _kind(
                u) != _kind(w) or not v or one.beyond(a) or one.beyond(b):
            continue
        for _ in range(120):  # (they may only touch)
            c, d = a + (b - a) * 0.382, a + (b - a) * 0.618
            p, q = one.by(c), one.by(d)
            if p is None or q is None:
                break
            a, b = (a, d) if abs(p) < abs(q) else (c, b)
        if one.same((a + b) / 2) and abs(one.by((a + b) / 2) or 0) < _TINY * max(1.0, abs(v)):
            x = (a + b) / 2
            sharp = (known for off in (7, 6, 5, 4) if (known := smooth.recognised(
                round(x, off))) is not None and abs(smooth.worth(known, 0.0) - x) < 1e-4)
            places.append(next((y for k in sharp if abs(one.by(y := smooth.worth(
                k, 0.0)) or 0.0) < 1e-13), x))
    return places


def _exact(x: float) -> tuple[float, smooth.Sum | None]:
    """The plain number near by; one found by touching is only half as sharp."""
    for off in (0, 6, 5):
        known = smooth.recognised(round(x, off) if off else x)
        if known is not None and abs(smooth.worth(known, 0.0) - x) < (2e-7 if off else 1e-7):
            return smooth.worth(known, 0.0), known
    if (known := _of_square(x)) is not None:
        return smooth.worth(known, 0.0), known
    return x, None


def _of_square(x: float) -> smooth.Sum | None:
    """«(1 + √5)/2»: what a square with small numbers comes to nothing at."""
    for a in range(1, 13):
        for b in range(-40, 41):
            c = -(a * x * x + b * x)
            if abs(c) < 1e4 and abs(c - round(c)) < 1e-10 * max(1.0, x * x):
                under = b * b + 4 * a * round(c)
                root = smooth.raised(smooth.number(under), Fraction(1, 2)) if under > 0 else None
                for by in (1, -1) if root else ():
                    known = smooth.plus(smooth.number(Fraction(-b, 2 * a)), smooth.times(
                        smooth.number(Fraction(by, 2 * a)), root))
                    if abs(smooth.worth(known, 0.0) - x) < 1e-9 * max(1.0, abs(x)):
                        return known
    return None


@dataclass(frozen=True)
class Piece:
    low: float
    high: float
    with_low: bool
    with_high: bool


@dataclass(frozen=True)
class Found:
    pieces: tuple[Piece, ...]
    step: smooth.Sum | None = None  # (all is the same again after it)


def _pieces(all_of: Sequence[One], places: list[float]) -> list[Piece]:
    def true(x, at_a_place=False):
        return all(one.true(x, at_a_place) for one in all_of)

    out: list[Piece] = []
    ends = [-math.inf, *places, math.inf]
    for low, high in itertools.pairwise(ends):
        if low != -math.inf and true(low, True):
            if out and out[-1].high == low:
                out[-1] = Piece(out[-1].low, low, out[-1].with_low, True)
            else:
                out.append(Piece(low, low, True, True))
        inside = high - max(1.0, abs(high)) if low == -math.inf and high != math.inf else (
            low + max(1.0, abs(low)) if high == math.inf and low != -math.inf else
            0.0137 if low == -math.inf else low + (high - low) * 0.4871)
        if true(inside):
            if out and out[-1].high == low and out[-1].with_high:
                out[-1] = Piece(out[-1].low, high, out[-1].with_low, False)
            else:
                out.append(Piece(low, high, False, False))
    return out


def found(all_of: Sequence[One], more: Sequence[One] = ()) -> Found | None:
    """``more``: something may change where these do."""
    places: list[float] = []
    for x in sorted(_exact(p)[0] for one in (*all_of, *more) for p in _changes(one)):
        if not places or x - places[-1] > 1e-7 * max(1.0, abs(x)):
            places.append(x)
    if len(places) < 14:
        return Found(tuple(_pieces(all_of, places)))
    if 0 < len(whole := _pieces(all_of, places)) < 4:  # (only the signs of it change for ever)
        return Found(tuple(whole))
    pieces = [p for p in _pieces(all_of, places) if p.low > -_FAR and p.high < _FAR]
    if not pieces:
        # (it changes for ever and is never true, or is true but for some places)
        return Found(()) if not _pieces(all_of, places) else None
    middle = [p for p in pieces if p.low > -_FAR / 2]
    for parts in sorted({Fraction(a, b) for a in range(1, 25) for b in (1, 2, 3, 4, 6)}):
        step = float(parts) * math.pi
        if step > _FAR / 2.2:
            break

        def moved(p, step=step):
            return any(abs(q.low - p.low - step) < 1e-6 and abs(q.high - p.high - step) < 1e-6 and (
                q.with_low, q.with_high) == (p.with_low, p.with_high) for q in pieces)

        if all(moved(p) for p in pieces if p.high + step < _FAR - 1) and any(
                p.high + step < _FAR - 1 for p in pieces):
            first = [p for p in middle
                     if -step / 2 + 1e-6 < (p.low + p.high) / 2 <= step / 2 + 1e-6]
            return Found(tuple(first), smooth.times(
                smooth.number(parts), smooth._alone(("k", "π"))))
    return None


# --- what stands in the turn ----------------------------------------------------------------------


_SIGN = re.compile("|".join(map(re.escape, sorted({*_SPELLED, *RELATIONS}, key=len, reverse=True))))
_WORD = re.compile(r"[^\W\d_]{2,}(?:-[^\W\d_]+)*")


def _apart(text: str) -> tuple[str, list[str]]:
    """The words around, and the pieces of signs."""
    known, words = smooth.names(), []

    def apart(met):
        if met[0] in known or not re.search(r"[а-яё]", met[0].casefold()) or met[0] == "пи":
            return met[0]
        words.append(met[0])
        return "\n"

    left = _WORD.sub(apart, re.sub(r"(?<=\S)\s*[.!?:]+(?=\s|$)", "\n", text))
    lines = [line.strip(" ,;.") for part in left.split("\n")
             for line in re.split(r";|,(?!\d)|(?<=[^а-яё]) и (?=[^а-яё])", part)]
    return " ".join(words), [line for line in lines if line]


def _parted(text: str) -> tuple[str, list[str]] | None:
    """The same, only of the lines that tell what is more or as much."""
    # («при каких x 3x < 5»: the letter is named first, and is no part of what follows)
    words, lines = _apart(re.sub(r"(?<=[а-яё] )([a-z]) +(?=[^а-яё]*\1)", "", text))
    lines = [line for line in lines if _SIGN.search(line)]
    if not lines or "?" in "".join(lines):
        return None
    return words, lines


def _letters(lines: list[str]) -> set[str]:
    known = smooth.names()
    told = [t.text for line in map(_spelled, lines) for t in shares.tokens(
        smooth.bracketed(line, known))]
    letters = {c for t in told if t not in known and t != "π" and (len(t) == 1 or re.fullmatch(
        "[a-z]{2,3}", t)) for c in t if c.isalpha()}
    if len(letters) > 1:
        letters.discard("e")
    return letters


def _together(lines: list[str]) -> both.Places:
    """Several letters, and where all the lines are true at once."""
    letters = tuple(sorted(_letters(lines)))
    offs = []
    for line in lines:
        line = both.times_between(_spelled(line), letters, tuple(smooth.names()))
        if _SIGN.findall(line) != ["="]:
            raise NotKnown("not as much on both sides")
        one, two = (_read(side, letters) for side in _SIGN.split(line))
        offs.append(lambda at, one=one, two=two: one(at) - two(at))
    return both.found(offs, letters, lambda x: _exact(x)[0])


def _asked_of(text: str, where: both.Places) -> both.Places:
    """«Найдите x + y, если …»: how much what is named beside the lines is there."""
    named = [p for p in _apart(text)[1] if not _SIGN.search(p) and re.search(r"[a-zх]", p)]
    if not named:
        return where
    if len(named) > 1:
        raise NotKnown("more than one thing is asked")
    side = _read(both.times_between(_spelled(named[0]), where.letters, tuple(smooth.names())),
                 where.letters)
    much = sorted({round(side(at), 9) for at in where.at})
    return both.Places((named[0],), tuple((x,) for x in much))


def _relations(lines: list[str]) -> tuple[list[One], str]:
    letters = _letters(lines)
    if len(letters) != 1:
        raise NotKnown("which letter")
    letter, out = next(iter(letters)), []
    for line in lines:
        line = _spelled(line)
        signs = [_SPELLED.get(s, s) for s in _SIGN.findall(line)]
        sides = [_read(side, letter) for side in _SIGN.split(line)]
        out += [One(a, b, RELATIONS[s]) for a, b, s in zip(
            sides, sides[1:], signs, strict=False)]
    return out, letter


# --- a formula, and what its letters are ----------------------------------------------------------


_GIVEN = re.compile(r"\s*([a-zа-я])\s*=\s*(-?\s*\d+(?:[.,]\d+)?(?:/\d+)?)\s*")


def _put_in(text: str) -> tuple[frozenset[str], str] | None:
    """«4(x + 3) + 5x, при x = 2»: the words, and how much it is with every letter told."""
    words, pieces = _apart(text)
    given = {m[1]: m[2] for p in pieces if (m := _GIVEN.fullmatch(p))}
    made = [p for p in pieces if not _GIVEN.fullmatch(p) and re.search(r"[-+*/^()√]|\d[a-zа-я]", p)]
    if not given or len(made) != 1 or _SIGN.search(made[0]):
        return None
    known = smooth.names()
    of = re.sub(r"(?<![^\W\d_])[a-zа-я]{2,}(?![^\W\d_])", lambda m: m[0] if m[
        0] in known or not {*m[0]} <= {*given} else "*".join(m[0]), made[0])  # («ax» is a times x)
    of = smooth.bracketed(_spelled(of), known)
    line = shares.tokens(of)
    if {t.text for t in line if len(t.text) == 1 and t.text.isalpha() and t.text not in {
            "π", "e"}} != set(given) - ({"e"} & set(given)):
        return None
    # (a letter by a number, a bracket or a letter is as many times it)
    of = re.sub(r"(?<=[\d)])\s*(?=[a-zа-я(])|(?<=(?<![^\W\d_])[a-zа-я])\s*(?=\()", "*", of)
    of = re.sub(r"(?<![^\W\d_])([a-zа-я])(?![^\W\d_])", lambda m: f"({given[m[1]]})", of)
    much = smooth.worth(smooth.read(of, known), 0.0)
    return _lemmas(words), _said(much)


# --- what is asked of what was found --------------------------------------------------------------


def _points(f: Found | both.Places) -> list[float] | None:
    return None if isinstance(f, both.Places) else [p.low for p in f.pieces] if f.step is None and all(
        p.low == p.high for p in f.pieces) else None


def _whole(f: Found | both.Places) -> list[int] | None:
    if isinstance(f, both.Places) or f.step is not None or any(math.inf in {abs(p.low), abs(p.high)} for p in f.pieces):
        return None
    return [n for p in f.pieces for n in range(math.ceil(p.low - _TINY), math.floor(
        p.high + _TINY) + 1) if (p.with_low or n > p.low + _TINY) and (
            p.with_high or n < p.high - _TINY)]


def _said(x: float, near: bool = False) -> str:
    if abs(x) == math.inf:
        return "∞" if x > 0 else "-∞"
    known = _exact(x)[1]
    if known is None:
        if near:
            return f"примерно {x:.5g}".replace(".", ",")
        raise NotKnown("no plain number")
    plain = smooth.as_number(known)
    return smooth.told(known) if plain is None else shares.told(plain)


def _is(name: str, x: float) -> str:
    try:
        return f"{name} = {_said(x)}"
    except NotKnown:
        return f"{name} {_said(x, True)}"


def _all(f: Found | both.Places, letter: str) -> str:
    if isinstance(f, both.Places):
        return " или ".join(", ".join(_is(name, x) for name, x in zip(
            f.letters, at, strict=True)) for at in f.at)
    again = "" if f.step is None else " + " + re.sub(
        r"^(-?[\d]*)\*?π(.*)$", r"\1πk\2", smooth.told(f.step))
    if not f.pieces:
        return "решений нет"
    if all(p.low == p.high for p in f.pieces):
        said = []
        for p in f.pieces:
            try:
                said.append(f"{letter} = {_said(p.low)}{again}")
            except NotKnown:
                if again:
                    raise
                said.append(f"{letter} примерно {p.low:.5g}".replace(".", ","))
        return " или ".join(said)
    return " ∪ ".join(f"{{{_said(p.low)}{again}}}" if p.low == p.high else (
        f"{'[' if p.with_low else '('}{_said(p.low, not again)}{again if p.low > -math.inf else ''}; "
        f"{_said(p.high, not again)}{again if p.high < math.inf else ''}{']' if p.with_high else ')'}")
        for p in f.pieces)


def _of_points(do):
    def told(f: Found, _letter: str) -> str | None:
        points = _points(f)
        if not points:
            return None
        return _said(float(do(points)))
    return told


def _of_whole(do):
    def told(f: Found, _letter: str) -> str | None:
        whole = _whole(f)
        return None if whole is None or not whole and do is not len else str(do(whole))
    return told


ASKS = {
    "all": _all, "how many whole": _of_whole(len), "least whole": _of_whole(min),
    "greatest whole": _of_whole(max), "sum of whole": _of_whole(sum),
    "how many": _of_points(len), "least": _of_points(min), "greatest": _of_points(max),
    "sum": _of_points(sum), "product": _of_points(math.prod),
    "sum of squares": _of_points(lambda a: sum(x * x for x in a)),
    "sum of cubes": _of_points(lambda a: sum(x ** 3 for x in a)),
}


PUT_IN = "with the letters told"


def _lemmas(words: str) -> frozenset[str]:
    return frozenset(shares._lemma(w) for w in words.split() if len(w) > 1)


def _of(text: str) -> tuple[frozenset[str], Found, str] | None:
    if (parts := _parted(text)) is None:
        return None
    try:
        if len(parts[1]) > 1 and len(_letters(parts[1])) > 1:
            return _lemmas(parts[0]), _asked_of(text, _together(parts[1])), ""
        all_of, letter = _relations(parts[1])
        what = found(all_of)
    except (NotKnown, *_WRONG, RecursionError):
        return None
    return None if what is None else (_lemmas(parts[0]), what, letter)


def lesson_path() -> Path:
    return shares._LESSONS / "holds.txt"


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
        if line[:1] != "#" and "|" in line and (put := _put_in(line.rpartition(" | ")[0])):
            if put[1] == line.rpartition(" | ")[2].strip():
                fits[put[0]] = {PUT_IN}
            continue
        if line[:1] == "#" or "|" not in line or (parts := _of(line.rpartition(" | ")[0])) is None:
            continue
        words, what, letter = parts
        true = set()
        for name, ask in ASKS.items():
            try:
                if ask(what, letter) == line.rpartition(" | ")[2].strip():
                    true.add(name)
            except (NotKnown, *_WRONG):
                continue
        fits[words] = fits.get(words, true) & true
    return {words: next(iter(names)) for words, names in fits.items() if len(names) == 1}


def answered(text: str, more: bool = False) -> str | None:
    """``more``: only where something is asked of the numbers, and not the numbers themselves."""
    if not _SIGN.search(text):
        return None
    try:
        put = _put_in(text)
    except (NotKnown, *_WRONG, RecursionError):
        return None
    if put is not None:
        asks = [told for told, name in lesson().items() if name == PUT_IN]
        return put[1] if put[0] in asks else None
    if (parts := _parted(text)) is None:
        return None
    words, known = _lemmas(parts[0]), lesson()
    if not words <= frozenset(w for told in known for w in told):
        return None  # (a word never met here may ask for something else)
    asks = [told for told in known if told <= words and known[told] != PUT_IN]
    if not asks and (words or "=" in parts[1][0]) or (of := _of(text)) is None:
        return None
    if not asks:
        asks = [frozenset()]  # (such a line by itself asks where it is true)
        known = {asks[0]: "all"}
    most = max(map(len, asks))
    names = {known[told] for told in asks if len(told) == most}
    if len(names) != 1 or more and names == {"all"}:
        return None
    try:
        return ASKS[next(iter(names))](of[1], of[2])
    except (NotKnown, *_WRONG):
        return None


__all__ = ["ASKS", "answered", "found", "lesson"]
