"""What a formula comes ever nearer to («lim(x→1) (x^2 - 1)/(x - 1)»), and what follows of it.

Given is one thing: to what the worth of a formula comes when its letter comes ever nearer to some
place, though at that place there may be nothing. How fast a formula grows is made of that: how
much more it is a step further, by the step, as the step comes near to nothing. No rule for any
formula («x² gives 2x») is written here: how fast it grows is reckoned at a few places, and the
formula that goes through them all is looked for and tried at others. What had grown so is that
turned round.

Which of these a sign or a word asks for («lim», «'», «d/dx», «∫ … dx», «производная») is not
told: a lesson of true lines (``nearing.txt``) is cut in every way into names, a formula, a letter
and a place, and a way of cutting is kept where one of these deeds makes all its lines true.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import shares, smooth
from debilgi.reckoning.shares import NotKnown, Token

FAR = "∞"
_MOST = 24  # the highest power looked at
_FORMULA, _LETTER, _PLACE, _TILL = "formula", "letter", "place", "till"

Row = tuple[Fraction, ...]  # by powers of the letter, the lowest first


# --- formulas of one letter: one row of powers by another -------------------------------------


def _row(values: Iterable) -> Row:
    values = [Fraction(v) for v in values]
    while len(values) > 1 and not values[-1]:
        values.pop()
    if len(values) > _MOST + 1:
        raise NotKnown("too high a power")
    return tuple(values)


def _plus(a: Row, b: Row, by: int = 1) -> Row:
    return _row(x + by * y for x, y in itertools.zip_longest(a, b, fillvalue=Fraction(0)))


def _times(a: Row, b: Row) -> Row:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for (i, x), (j, y) in itertools.product(enumerate(a), enumerate(b)):
        out[i + j] += x * y
    return _row(out)


def _parted(a: Row, b: Row) -> tuple[Row, Row]:
    """How many times ``b`` goes into ``a``, and what is left."""
    left, out = list(a), [Fraction(0)] * max(1, len(a) - len(b) + 1)
    while len(left) >= len(b) and any(left):
        at = len(left) - len(b)
        out[at] = left[-1] / b[-1]
        for i, y in enumerate(b):
            left[at + i] -= out[at] * y
        left.pop()
    return _row(out), _row(left or [0])


def _at(a: Row, x: Fraction) -> Fraction:
    return sum((c * x ** n for n, c in enumerate(a)), Fraction(0))


@dataclass(frozen=True)
class Formula:
    up: Row
    down: Row = (Fraction(1),)

    def __post_init__(self) -> None:
        if not any(self.down):
            raise NotKnown("by nothing")

    def __add__(self, other: Formula) -> Formula:
        return Formula(_plus(_times(self.up, other.down), _times(other.up, self.down)),
                       _times(self.down, other.down))

    def __sub__(self, other: Formula) -> Formula:
        return self + other * Formula(_row([-1]))

    def __mul__(self, other: Formula) -> Formula:
        return Formula(_times(self.up, other.up), _times(self.down, other.down))

    def __truediv__(self, other: Formula) -> Formula:
        return Formula(_times(self.up, other.down), _times(self.down, other.up))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Formula) and _times(self.up, other.down) == _times(
            other.up, self.down)

    __hash__ = None

    def at(self, x: Fraction) -> Fraction | None:
        down = _at(self.down, x)
        return _at(self.up, x) / down if down else None

    def of(self, inner: Formula) -> Formula:
        """With another formula in the place of the letter."""
        def put(row: Row) -> Formula:
            out = Formula(_row([0]))
            for c in reversed(row):
                out = out * inner + Formula(_row([c]))
            return out

        return put(self.up) / put(self.down)

    def simple(self) -> Formula:
        one, other = self.up, self.down
        while any(other):
            one, other = other, _parted(one, other)[1]
        up, down = _parted(self.up, one)[0], _parted(self.down, one)[0]
        return Formula(_row(c / down[-1] for c in up), _row(c / down[-1] for c in down))


LETTER = Formula(_row([0, 1]))


def _formula(node: shares.Node, letter: str, known: shares.Signs) -> Formula:
    if node.letter:
        if node.letter != letter:
            raise NotKnown(node.letter)
        return LETTER
    if not node.letters:
        worth = known.worth(node)
        if worth is None:
            raise NotKnown("nothing comes of it")
        return Formula(_row([worth]))
    sign = known.known.get((node.sign, node.place))
    if sign is None or sign.way not in shares.SIGN_WAYS:
        raise NotKnown(str(node.sign))
    if node.place == "between":
        one, two = _formula(node.left, letter, known), _formula(node.right, letter, known)
    else:
        one, two = _formula(node.left, letter, known), Formula(_row([sign.other]))
        if sign.on_left:
            one, two = two, one
    i = shares.SIGN_WAYS.index(sign.way)
    if i < 4:
        return (one + two, one - two, one * two, one / two if any(two.up) else None)[i] or _none()
    if i == 4 and len(two.simple().up) == len(two.simple().down) == 1:
        n = two.at(Fraction(0))
        if n == int(n) and abs(n) <= _MOST:
            out = Formula(_row([1]))
            for _ in range(abs(int(n))):
                out = out * one
            return out if n >= 0 else Formula(_row([1])) / out
    raise NotKnown(str(node.sign))


def _none() -> Formula:
    raise NotKnown("by nothing")


# --- the deeds ------------------------------------------------------------


def nears(formula: Formula, place) -> Fraction | str | None:
    """What it comes to as its letter comes ever nearer to ``place``."""
    up, down = formula.up, formula.down
    if place in {FAR, f"-{FAR}"}:
        if len(up) < len(down) or not any(up):
            return Fraction(0)
        if len(up) == len(down):
            return up[-1] / down[-1]
        below = (up[-1] / down[-1] < 0) != (place != FAR and (len(up) - len(down)) % 2 == 1)
        return f"-{FAR}" if below else FAR
    step = _row([-place, 1])
    while any(up) and not _at(up, place) and not _at(down, place):
        up, down = _parted(up, step)[0], _parted(down, step)[0]  # (it is so all around the place)
    return Formula(up, down).at(place)


def grows_at(formula: Formula, place) -> Fraction | None:
    """How fast: how much more a step further, by the step, as the step comes near to nothing."""
    if isinstance(place, str) or (here := formula.at(place)) is None:
        return None
    further = formula.of(Formula(_row([place, 1])))
    return nears((further - Formula(_row([here]))) / LETTER, Fraction(0))


def _through(places: Sequence[tuple[Fraction, Fraction]]) -> Row:
    """The row of powers that goes through all of these."""
    out = _row([0])
    for x, y in places:
        part = _row([y])
        for other, _ in places:
            if other != x:
                part = _times(part, _row([-other / (x - other), 1 / (x - other)]))
        out = _plus(out, part)
    return out


def grows(formula: Formula) -> Formula | None:
    """How fast at any place, as a formula: found by a few places, tried at more."""
    formula = formula.simple()
    twice = _times(formula.down, formula.down)
    need = len(formula.up) + len(formula.down)
    seen = []
    for x in map(Fraction, range(1, 6 * _MOST)):
        if (fast := grows_at(formula, x)) is not None:
            seen.append((x, fast * _at(twice, x)))
        if len(seen) == need + 3:
            break
    found = _through(seen[:need])
    if any(_at(found, x) != y for x, y in seen[need:]):
        return None
    return Formula(found, twice).simple()


def had_grown(formula: Formula) -> Formula | None:
    """Of what this is how fast it grows. (One of them: any number more grows the same.)"""
    formula = formula.simple()
    if len(formula.down) > 1:
        return None
    left, out = formula.up, Formula(_row([0]))
    while any(left):
        power = Formula(_row([0] * len(left) + [1]))
        fast = grows(power).up
        if len(fast) != len(left):
            return None
        part = Formula(_row([left[-1] / fast[-1]]))
        out, left = out + part * power, _plus(left, (part * Formula(fast)).up, -1)
    return out if grows(out) == formula else None


def _gathered(f, place) -> tuple | float | None:
    """How much lies under it between two places (``smooth``)."""
    if not isinstance(place, Ends):
        return None
    ends = [e if isinstance(e, (str, tuple)) else smooth.number(e) for e in (place.at, place.to)]
    try:
        return smooth.between(f if isinstance(f, tuple) else _as_smooth(f), *ends)
    except (NotKnown, ValueError, ZeroDivisionError, OverflowError):
        return None


@dataclass(frozen=True)
class Ends:
    at: object
    to: object


def _smooth(deed: str, made: tuple, place) -> tuple | None:
    """The same of a formula with sin, ln and the like in it (``smooth``)."""
    try:
        if place is None:
            return smooth.grows(made) if deed == "grows" else smooth.had_grown(made) if (
                deed == "had grown") else None
        if deed == "had grown" or deed == "grows" and isinstance(place, str):
            return None
        at = place if isinstance(place, str) else smooth.worth(place, 0.0) if isinstance(
            place, tuple) else float(place)
        if deed == "grows":
            quick = smooth.grows(made)
            much = smooth.worth(quick, at)
            return smooth.recognised(much) or smooth.put(
                quick, place if isinstance(place, tuple) else smooth.number(place))
        much = smooth.comes_to(lambda x: smooth.worth(made, x), at)
    except (NotKnown, ValueError, ZeroDivisionError, OverflowError):
        return None
    return None if much is None else smooth.recognised(much)


def _as_smooth(f: Formula) -> tuple:
    up, down = (smooth.of_row(row) for row in (f.up, f.down))
    return smooth.times(up, smooth.raised(down, Fraction(-1)))


def _deed(name: str, plain):
    return lambda f, place: None if isinstance(place, Ends) else _smooth(
        name, f, place) if isinstance(f, tuple) else plain(f, place)


DEEDS = {
    "nears": _deed("nears", lambda f, place: None if place is None else nears(f, place)),
    "grows": _deed("grows", lambda f, place: grows(f) if place is None else grows_at(f, place)),
    "had grown": _deed("had grown", lambda f, place: None if place is not None else (
        had_grown(f) or _smooth("had grown", _as_smooth(f), None))),
    "gathered": _gathered,
}


# --- how it is written ------------------------------------------------------------


_APART = frozenset({"=", "'", "→", FAR, "∫", "∂"})  # (no part of a formula)
Frame = tuple[str, ...]  # words and signs as they stand, and holes


def _line(text: str) -> list[Token]:
    # («dx» is a sign and the letter it goes with)
    text = re.sub(r"(?<![^\W\d_])d([a-zа-я])(?![^\W\d_])", r"∂ \1", text)
    text = re.sub(r"(?<![^\W\d_])d\s*/\s*∂", "∂/∂", text)
    text = re.sub(r"->|⟶", "→", text.replace("′", "'").replace("’", "'"))
    text = re.sub(r"(?<![^\W\d_])бесконечност\w+", FAR, text)
    # («∫ ((4 dx)/(2 + x^2))»: brackets about all of it say nothing)
    text = re.sub(r"∫\s*\(((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)(?=\s*(?:$|[=?.\n]))",
                  lambda m: f"∫ {m[1]}" if "∂" in m[1] else m[0], text)
    # («∫ (4 dx)/(2 + x^2)»: the letter it goes by stands among what is multiplied)
    text = re.sub(r"(∫[^()]*)\(([^()]*?)\s*∂ (\w)\)\s*/\s*(\((?:[^()]|\([^()]*\))*\)|\w+)",
                  lambda m: f"{m[1]}({m[2].strip() or 1})/{m[4]} ∂ {m[3]}", text)
    # (what stands low and what stands high at the sign: «∫_1^e», «∫₁ᵉ»)
    text = re.sub(rf"∫\s*_\s*({_ONE})\s*\^\s*({_ONE})", r"∫ ⌊ \1 ⌈ \2 ⌋ ", text)
    # («∫ 4dx/(2 + 3x^2)», «∫ dx/x»: the same with no brackets about what is divided)
    text = re.sub(rf"([∫⌋]\s*)({_ONE}|\d*\w)?\s*∂ (\w)\s*/\s*({_ONE}|\w+)",
                  lambda m: f"{m[1]}({m[2] or 1})/({m[4]}) ∂ {m[3]}", text)
    return shares.tokens(text)


_ONE = r"-?(?:\d+(?:[.,]\d+)?|∞|π|e)|\((?:[^()]|\([^()]*\))*\)"


def _holds(line: Sequence[Token], known: shares.Signs) -> shares.Node | None:
    if not line or line[-1].key in {"+", "-", "*", "/", "^", "("} or any(
            t.key in _APART for t in line):
        return None
    try:
        return known.tree(line)
    except NotKnown:
        return None


def _place(line: Sequence[Token], known: shares.Signs):
    keys = "".join(t.key for t in line)
    if (far := keys.strip("()").lstrip("+")) in {FAR, f"-{FAR}"}:
        return far
    if not line or any(t.key in _APART for t in line):
        return None
    node = _holds(line, known)
    try:
        if node is not None and not node.letters and any(t.kind == "num" for t in line):
            return known.worth(node)
    except NotKnown:
        pass
    try:
        return smooth.of_tokens(line, smooth.names(), "")
    except NotKnown:
        return None


def _is_place(line: Sequence[Token]) -> bool:
    return all(t.kind == "num" or t.key in {"-", "+", "/", "*", FAR, "π"} for t in line)


def _may_be_place(line: Sequence[Token]) -> bool:
    """More than numbers may be told as a place, where it is known that one stands there."""
    return _balanced(line) and all(
        _is_place([t]) or t.key in {"e", "√", "^", "(", ")"} or t.text in smooth.names()
        for t in line)


@dataclass(frozen=True)
class Cut:
    formula: Formula | tuple
    letter: str
    place: object


def _cut_by(frame: Frame, line: Sequence[Token], known: shares.Signs) -> Iterator[Cut]:
    """The ways this line can be read by the frame."""
    def go(at: int, to: int, got: dict) -> Iterator[dict]:
        if to == len(frame):
            if at == len(line):
                yield got
            return
        hole, rest = frame[to], len(frame) - to - 1
        if hole == _LETTER:
            if at < len(line) and shares._is_letter(line[at]):
                yield from go(at + 1, to + 1, {**got, hole: line[at].text})
        elif hole in {_FORMULA, _PLACE, _TILL}:
            for end in range(len(line) - rest, at, -1):
                if hole == _FORMULA and not _balanced(line[at:end]) or (
                        hole != _FORMULA and not _may_be_place(line[at:end])):
                    continue
                yield from go(end, to + 1, {**got, hole: line[at:end]})
        elif at < len(line) and line[at].key == hole:
            yield from go(at + 1, to + 1, got)

    for got in go(0, 0, {}):
        made, letters = got[_FORMULA], {t.text for t in got[_FORMULA] if shares._is_letter(t)}
        if len(letters) > 1:
            letters.discard("e")
        letter = got.get(_LETTER) or (next(iter(letters)) if len(letters) == 1 else None)
        if letter is None or not letters <= {letter}:
            continue
        place = _place(got[_PLACE], known) if _PLACE in got else None
        if _PLACE in got and place is None:
            continue
        if _TILL in got:
            if (till := _place(got[_TILL], known)) is None:
                continue
            place = Ends(place, till)
        try:
            if isinstance(place, tuple) or (node := _holds(made, known)) is None:
                raise NotKnown("more than such a formula")
            yield Cut(_formula(node, letter, known), letter, place)
        except NotKnown:
            if any(t.key in _APART for t in made):
                continue
            try:
                yield Cut(smooth.of_tokens(made, smooth.names(), letter), letter, place)
            except NotKnown:
                continue


def _balanced(line: Sequence[Token]) -> bool:
    depth = 0
    for t in line:
        depth += {"(": 1, ")": -1}.get(t.key, 0)
        if depth < 0:
            return False
    return not depth


def _frames(line: Sequence[Token]) -> Iterator[Frame]:
    """Every way to cut it into names, one formula, and at most one letter and one place."""
    signs = {"+", "-", "*", "/", "^"}
    size = len(line)
    for a, b in itertools.combinations(range(size + 1), 2):
        inside = line[a:b]
        if not _balanced(inside) or not any(map(shares._is_letter, inside)):
            continue
        rest = [(n, t) for n, t in enumerate(line) if not a <= n < b]
        letters = [n for n, t in rest if shares._is_letter(t)]
        spans, n = [], 0
        while n < size:
            if not a <= n < b and _is_place(line[n:n + 1]) and line[n].key != "/":
                end = n + 1
                while end < size and not a <= end < b and _is_place(line[end:end + 1]):
                    end += 1
                spans.append((n, end))
                n = end
            n += 1
        if len(spans) > 2:
            continue
        # (the letter that stands apart is the one of the formula, or only a name: «y = x^2»)
        own = {t.text for t in inside if shares._is_letter(t)}
        frame, n = [], 0
        while n < size:
            if n == a:
                frame.append(_FORMULA)
                n = b
            elif (span := next((i for i, s in enumerate(spans) if s[0] == n), None)) is not None:
                frame.append(_TILL if span else _PLACE)
                n = spans[span][1]
            else:
                frame.append(_LETTER if n in letters and line[n].text in own else line[n].key)
                n += 1
        names = {t for t in frame if t not in {_FORMULA, _LETTER, _PLACE, _TILL}}
        if frame.count(_LETTER) < 2 and len(letters) < 3 and any(
                t.isalpha() and len(t) > 1 or not t.isalnum() for t in names - {"(", ")", "="}
        ) and not names & (signs - {"/"}):
            yield tuple(frame)


@dataclass(frozen=True)
class Lesson:
    frames: dict[Frame, str]


def learn(lines: Iterable[str], known: shares.Signs) -> Lesson:
    """«lim(x→2) (x + 3) = 5»: what is on the left of the last «=» comes to what is on its right."""
    rows = []
    for line in lines:
        tokens = _line(line)
        at = max((n for n, t in enumerate(tokens) if t.key == "="), default=0)
        if at:
            rows.append((tokens[:at], tokens[at + 1:]))
    true: dict[tuple[Frame, str], int] = defaultdict(int)
    false: set[tuple[Frame, str]] = set()
    for frame in {f for line, _ in rows for f in _frames(line)}:
        for line, comes in rows:
            for cut in _cut_by(frame, line, known):
                for name, deed in DEEDS.items():
                    if _same(deed(cut.formula, cut.place), comes, cut.letter, known):
                        true[frame, name] += 1
                    else:
                        false.add((frame, name))
    kept: dict[Frame, set[str]] = defaultdict(set)
    for (frame, name), times in true.items():
        if times > 1 and (frame, name) not in false:
            kept[frame].add(name)
    return Lesson({f: next(iter(names)) for f, names in kept.items() if len(names) == 1})


def _same(found, comes: Sequence[Token], letter: str, known: shares.Signs) -> bool:
    if found is None:
        return False
    if isinstance(found, float):
        return False
    if isinstance(found, tuple):
        try:
            there = smooth.of_tokens(comes, smooth.names(), letter)
        except NotKnown:
            return False
        return smooth.alike(found, lambda x: smooth.worth(there, x))
    if not isinstance(found, Formula):
        return found == _place(comes, known)
    node = _holds(comes, known)
    try:
        return node is not None and set(node.letters) <= {letter} and _formula(
            node, letter, known) == found
    except NotKnown:
        return False


def lesson() -> tuple[Lesson, shares.Lesson] | None:
    path = shares._LESSONS / "nearing.txt"
    if (known := shares.lesson()) is None:
        return None
    try:
        return _learnt(path, path.stat().st_mtime_ns, id(known)), known
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int, _known: int) -> Lesson:
    return learn([line for line in path.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.startswith("#")], shares.lesson().signs)


# --- answering ------------------------------------------------------------


def _told(formula: Formula, letter: str) -> str:
    def row(values: Row) -> str:
        said = ""
        for n, c in reversed(list(enumerate(values))):
            if not c:
                continue
            much, power = abs(c), letter + (f"^{n}" if n > 1 else "") if n else ""
            part = power if n and much.numerator == 1 else f"{much.numerator}{power}"
            part += f"/{much.denominator}" if much.denominator > 1 else ""
            said += (" - " if c < 0 else " + ") + part if said else ("-" if c < 0 else "") + part
        return said or "0"

    up, down = row(formula.up), row(formula.down)
    if len(formula.down) == 1:
        return up
    return f"{f'({up})' if ' ' in up else up}/({down})"


def _called_by_letters(line: list[Token], known: set[str]) -> tuple[list[Token], dict[str, str]]:
    """«lim(яблоко→2) (яблоко + 1)»: a word that nobody taught and that comes again is a letter."""
    times = Counter(t.key for t in line if t.kind == "word" and len(t.text) > 1)
    free = (c for c in "xyzuvwpqrst" if all(t.text != c for t in line))
    put = {w: next(free) for w, n in times.items() if n > 1 and w not in known and len(times) < 9}
    return [replace(t, text=put[t.key], key=put[t.key]) if t.key in put else t for t in line], {
        c: next(t.text for t in line if t.key == w) for w, c in put.items()}


def answered(text: str, before: Iterable[str] = (), roots: bool = False) -> str | None:
    """What a line of such signs, or a bidding in words, comes to; with ``roots`` a line of
    numbers and roots too, about how much where it has no end."""
    from debilgi.reckoning import calls

    if (ready := lesson()) is None or not ready[0].frames:
        return None
    (known, shared), told = ready, {}
    text = re.sub(r"[′’]", "'", shares._plain(text))
    for line in before:
        told |= calls.told_in(line)[0]
    own, rest = calls.told_in(text)
    told |= own
    for name, what in told.items():  # («f'(3)» is asked of what f was told to be)
        if len(what.places) == 1 and (name + "'" in rest or name + "(" in rest):
            rest = re.sub(rf"(?<!\w){re.escape(name)}(?=')", f"({what.how})", rest)
            if re.search(rf"(?<!\w){re.escape(name)}\(", rest) and (how := calls.reading()):
                try:
                    rest = calls.in_full(rest, told, how)
                except calls.NoEnd:
                    return None
    rest = smooth.bracketed(rest, smooth.names())
    line = [t for t in _line(rest) if t.key not in set("?!.,:;") or t.kind == "num"]
    words = {w for way in shared.ways.get(("=",), ()) for w in way.met}
    marks = {t for frame in known.frames for t in frame} - {
        _FORMULA, _LETTER, _PLACE, _TILL, "(", ")", "=", "/"}
    line, called = _called_by_letters(line, marks | words | {
        n.casefold() for n in smooth.names()})
    asks = any(t.key in marks for t in line)
    if not asks and not any(t.key in {"π", "e"} or t.text in smooth.names() or (
            roots and t.key == "√") for t in line):
        return None
    start = 0
    while start < len(line) and line[start].kind == "word" and line[start].key in words and (
            line[start].key not in marks) and not shares._is_letter(line[start]):
        start += 1
    if start < len(line) and line[-1].key == "=":
        line = line[:-1]  # («(x^2)' = ?»)
    line = line[start:]
    if not asks:
        return _plain_worth(line)
    alone = [w for w in told.values() if len(w.places) == 1]
    said = _by_frames(known, shared.signs, line, called, text)
    if said is None and len(alone) == 1 and not any(map(shares._is_letter, line)):
        # («Найдите производную функции. f(x) = 3cos3x»: of which one was told)
        more = _line(smooth.bracketed(f"({alone[0].how})", smooth.names()))
        said = _by_frames(known, shared.signs, [*line, *more], called, text)
    if said is None and (parted := re.match(r"[^.\d]+\.\s+(?=\S)", text)):
        after = text[parted.end():]  # («Вычислите интеграл. ∫ …»: the bidding is a line by itself)
        if any(t.key in marks for t in _line(after)):
            return answered(after, [*before, parted[0]])
    return said


def _plain_worth(line: Sequence[Token]) -> str | None:
    """«sin(π/6)», «ln(e^2)»: a number by itself, and where it has no end, about how much."""
    try:
        made = smooth.of_tokens(line, smooth.names(), "")
        much = smooth.worth(made, 0.0)
    except (NotKnown, ValueError, ZeroDivisionError, OverflowError):
        return None
    exact = smooth.recognised(much)
    if exact is not None:
        said = smooth.told(exact)
        asked = "".join(t.text for t in line if t.key not in set("()*") and (
            len(t.text) < 2 or t.kind == "num" or t.text in smooth.names()))
        if re.sub(r"[()*]", "", said) != asked:
            return said  # (of «π» itself it is asked how much that is)
    return _about(much) if abs(much) < 1e4 else None


def _about(much: float) -> str:
    return f"примерно {much:.5g}".replace(".", ",")


_LOG_OF = r"ln\(((?:[^()]|\([^()]*\))*[a-z](?:[^()]|\([^()]*\))*)\)"


def _in_signs(found, letter: str, text: str) -> str:
    if isinstance(found, float):
        return _about(found)
    if isinstance(found, tuple):
        return smooth.told(found, letter)
    if isinstance(found, Formula):
        return _told(found, letter)
    return found if isinstance(found, str) else shares.told(found, text)


def _by_frames(known: Lesson, signs: shares.Signs, line, called, text: str) -> str | None:
    comes = {}
    for frame, name in known.frames.items():
        for cut in _cut_by(frame, line, signs):
            found = DEEDS[name](cut.formula, cut.place)
            if found is not None:
                letter = called.get(cut.letter, cut.letter)
                said = _in_signs(found, letter, text)
                if name == "had grown":
                    said = re.sub(_LOG_OF, r"ln|\1|", said) if (
                        "ln" not in text) else said
                    said += " + C"
                comes[said] = None
            break
    return next(iter(comes)) if len(comes) == 1 else None
