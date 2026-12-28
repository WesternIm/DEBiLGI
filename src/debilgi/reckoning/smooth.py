"""Formulas with sin, ln, e^x and roots, and how fast they grow (``nearing`` for the rest).

What such a deed does with a number the machine has ready; that «sin» is the name of one of them is
learnt from true lines (``smooth.txt``). How fast it grows is written nowhere: it is reckoned by
coming nearer at a few places, and what always gives just that is looked for among short formulas
of the deeds in hand («how fast sin grows is cos»). The same way it is found how fast a sum, a
product, a power and a deed done upon a deed grow. What was found so is then used on any formula,
and what comes of it is held against the coming nearer once more.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import shares
from debilgi.reckoning.heaps import Tree
from debilgi.reckoning.shares import NotKnown

# a formula: a sum of (what is multiplied, how many times); what is multiplied: (base, power)s
Sum = tuple
ZERO: Sum = ()
X = ("x",)
_E, _PI = "e", "π"
_DEEDS: dict[str, Callable[[float], float]] = {
    "sine": math.sin, "cosine": math.cos, "tangent": math.tan,
    "cotangent": lambda x: math.cos(x) / math.sin(x), "times raised": math.log,
    "undone sine": math.asin, "undone cosine": math.acos, "undone tangent": math.atan,
    "undone cotangent": lambda x: math.pi / 2 - math.atan(x)}
_ADD, _SUB, _MUL, _DIV, _POW = shares.SIGN_WAYS[:5]
_PLACES = (0.37, 0.83, 1.21, 1.43)
_WITHIN, _BEYOND = (0.11, 0.23, 0.37, 0.47), (1.13, 1.27, 1.39, 1.51)
_NEAR = 1e-7


def _sum(terms: Mapping) -> Sum:
    return tuple(sorted(((m, c) for m, c in terms.items() if c), key=repr))


def number(value) -> Sum:
    return _sum({(): Fraction(value)})


def _alone(base, power=Fraction(1)) -> Sum:
    return (((((base, power),)), Fraction(1)),)


def of_row(row: Iterable[Fraction]) -> Sum:
    return _sum({((X, Fraction(n)),) if n else (): c for n, c in enumerate(row)})


def as_number(a: Sum) -> Fraction | None:
    return Fraction(0) if not a else a[0][1] if len(a) == 1 and not a[0][0] else None


def plus(a: Sum, b: Sum, by: int = 1) -> Sum:
    out = dict(a)
    for m, c in b:
        out[m] = out.get(m, 0) + by * c
    return _sum(out)


def times(a: Sum, b: Sum) -> Sum:
    for one, other in ((a, b), (b, a)):
        if len(one) > 1 and len(other) == 1 and ("s", one) in dict(other[0][0]):
            # (a sum by a power of itself is one power more)
            left = {f: p for f, p in other[0][0] if f != ("s", one)}
            return times(_sum({tuple(sorted(left.items(), key=repr)): other[0][1]}),
                         raised(one, dict(other[0][0])["s", one] + 1))
    out: Sum = ZERO
    for (m, c), (n, d) in itertools.product(a, b):
        powers, much, opened = dict(m), c * d, []
        for base, power in n:
            powers[base] = (plus(powers.get(base, ZERO), power) if base[0] == "a"
                            else powers.get(base, 0) + power)
        kept = {}
        for base, power in powers.items():
            if base[0] == "a":
                if (n_ := as_number(power)) is not None and (base[1] != _E or not n_):
                    opened.append(raised(number(base[1] if n_ else 1), n_))
                    continue
            elif base[0] == "n":
                whole = power.numerator // power.denominator
                much *= Fraction(base[1]) ** whole
                power -= whole
            elif base[0] == "s" and power == 1:
                opened.append(base[1])
                continue
            if power:
                kept[base] = power
        roots = [b for b, p in kept.items() if b[0] == "n" and p == Fraction(1, 2)]
        if len(roots) > 1:  # («√3√8» is 2√6)
            under = math.prod(b[1] for b in roots)
            kept = {b: p for b, p in kept.items() if b not in roots}
            opened.append(raised(number(under), Fraction(1, 2)))
        one = _sum({tuple(sorted(kept.items(), key=repr)): much})
        for more in opened:
            one = times(one, more)
        out = plus(out, one)
    return out


def raised(a: Sum, power: Fraction) -> Sum:
    power = Fraction(power)
    if power == 1:
        return a
    if not power:
        return number(1)
    if not a:
        if power < 0:
            raise NotKnown("by nothing")
        return ZERO
    if len(a) > 1:
        return _alone(("s", a), power)
    (m, c), = a
    out = number(1)
    if (exact := shares._root(c ** abs(power.numerator), power.denominator)) is not None:
        out = number(exact if power > 0 else 1 / exact)
    elif c < 0:
        raise NotKnown("no such root")
    elif power.denominator == 2 and c.numerator * c.denominator < 10 ** 8:
        # («√(8/3)» is 2√6/3)
        under, times_ = c.numerator * c.denominator, Fraction(1, c.denominator)
        for n in range(2, math.isqrt(under) + 1):
            while n * n <= under and not under % (n * n):
                under, times_ = under // (n * n), times_ * n
        whole = (power - Fraction(1, 2)).numerator
        out = _sum({((("n", under), Fraction(1, 2)),): times_ * c ** whole})
    else:
        for n, by in ((c.numerator, power), (c.denominator, -power)):
            if n != 1:
                out = times(out, times(_alone(("n", n), Fraction(0) + by), number(1)))
    return times(out, _sum({tuple(sorted(((b, times(p, number(power)) if b[0] == "a" else p * power)
                                         for b, p in m), key=repr)): Fraction(1)}))


def raised_to(base, power: Sum) -> Sum:
    """A number to a formula: «2^x», «e^(3x)»."""
    if (n := as_number(power)) is not None and base != _E:
        return raised(number(base), n)
    if base == _E and len(power) == 1 and len(power[0][0]) == 1 and (
            power[0][0][0][0][:2] == ("f", "times raised")) and power[0][0][0][1] == 1:
        return raised(power[0][0][0][0][2], power[0][1])
    return _alone(("a", base), power) if power else number(1)


def done(deed: str, inner: Sum) -> Sum:
    if deed == "times raised" and len(inner) == 1 and inner[0][1] == 1 and len(
            inner[0][0]) == 1 and inner[0][0][0][0] == ("a", _E):
        return inner[0][0][0][1]
    out = _alone(("f", deed, inner))
    if not _has_letter(inner) and (known := recognised(worth(out, 0.0))) is not None:
        return known
    return out


def _has_letter(a: Sum) -> bool:
    return X in _bases(a)


def _bases(a: Sum) -> set:
    out = set()
    for m, _ in a:
        for base, power in m:
            out.add(base)
            for inner in (*(p for p in base[1:] if isinstance(p, tuple)),
                          *((power,) if isinstance(power, tuple) else ())):
                out |= _bases(inner)
    return out


def worth(a: Sum, x: float) -> float:
    """How much it is at a place, as near as the machine reckons."""
    out = 0.0
    for m, c in a:
        one = float(c)
        for base, power in m:
            kind = base[0]
            if kind == "a":
                one *= (math.e if base[1] == _E else float(base[1])) ** worth(power, x)
                continue
            much = x if kind == "x" else math.pi if kind == "k" else float(
                base[1]) if kind == "n" else worth(base[1], x) if kind == "s" else _DEEDS[
                    base[1]](worth(base[2], x))
            if much < 0 and power.denominator % 2 and power.denominator > 1:
                much = -(-much) ** float(power) if power.numerator % 2 else (-much) ** float(power)
            else:
                much = much ** (int(power) if power.denominator == 1 else float(power))
            if isinstance(much, complex):
                raise ValueError("no such root")
            one *= much
        out += one
    return out


def where(a: Sum) -> tuple[float, ...]:
    """Places at which it is anything («arcsin x» is nothing beyond one)."""
    for places in (_PLACES, _WITHIN, _BEYOND):
        try:
            for x in places:
                worth(a, x)
        except _WRONG:
            continue
        return places
    raise NotKnown("nowhere")


def put(a: Sum, place: Sum) -> Sum:
    """The formula with this in the letter's place."""
    out = ZERO
    for m, c in a:
        one = number(c)
        for base, power in m:
            one = times(one, raised_to(base[1], put(power, place)) if base[0] == "a" else raised(
                place if base == X else done(base[1], put(base[2], place)) if base[0] == "f" else
                put(base[1], place) if base[0] == "s" else _alone(base), power))
        out = plus(out, one)
    return out


_WRONG = (ValueError, ZeroDivisionError, OverflowError)


def recognised(value: float) -> Sum | None:
    """The plain number that this is, where it is one."""
    if not math.isfinite(value) or abs(value) > 1e6:
        return None
    for by in (number(1), _alone(("k", _PI)), _alone(("a", _E), number(1)),
               raised(_alone(("k", _PI)), Fraction(-1)),
               raised(_alone(("a", _E), number(1)), Fraction(-1))):
        much = value / worth(by, 0.0)
        for parts, off in ((36, 1e-8), (1000, 1e-12)):
            near = Fraction(much).limit_denominator(parts)
            if abs(float(near) - much) < off * max(1.0, abs(much)) and (near or abs(value) < 1e-8):
                return times(number(near), by)
    square = Fraction(value * value).limit_denominator(60)
    if square.numerator < 10000 and abs(float(square) - value * value) < 1e-9 * value * value:
        return times(number(-1 if value < 0 else 1), raised(number(square), Fraction(1, 2)))
    return None


# --- coming nearer ----------------------------------------------------------------------


def _drawn(values: list[tuple[float, float]]) -> tuple[float, float]:
    """Where a row of (step, worth) goes as the step comes to nothing, and how sure that is."""
    steps, row = [h for h, _ in values], [v for _, v in values]
    best, off = row[-1], float("inf")
    for far in range(1, len(row)):
        after = [(steps[i] * row[i + 1] - steps[i + far] * row[i]) / (steps[i] - steps[i + far])
                 for i in range(len(row) - 1)]
        for a, b in itertools.pairwise(after):
            if abs(a - b) < off:
                best, off = b, abs(a - b)
        row = after
    return best, off


def comes_to(of: Callable[[float], float], place, sides=(1, -1)) -> float | None:
    """What it comes to by coming nearer from both sides, where that is one and the same."""
    found = []
    if isinstance(place, str):
        sides = (-1,) if place.startswith("-") else (1,)
    for side in sides:
        row = []
        for n in range(2, 13):
            step = side * 2.0 ** -n
            try:
                row.append((step, of(1 / step if isinstance(place, str) else place + step)))
            except _WRONG:
                continue
        if len(row) < 6:
            continue
        value, off = _drawn(row)
        if off > _NEAR * max(1.0, abs(value)):
            return None
        found.append(value)
    if not found or max(found) - min(found) > 1e-6 * max(1.0, abs(found[0])):
        return None
    return sum(found) / len(found)


def fast(of: Callable[[float], float], x: float) -> float | None:
    try:
        here = of(x)
    except _WRONG:
        return None
    return comes_to(lambda y: (of(y) - here) / (y - x), x)


# --- what is found of growing ------------------------------------------------------------


_WAYS = (_ADD, _SUB, _MUL, _DIV)


def _always(names: Mapping[str, list[float]], wanted: list[float], most: int,
            ways=_WAYS) -> Tree | None:
    """The shortest formula of these that gives what is wanted in every case."""
    def fits(row) -> bool:
        return all(abs(v - w) < 1e-6 * max(1.0, abs(w)) for v, w in zip(row, wanted, strict=True))

    if None in wanted:
        return None
    seen: set = set()
    made: list[list[tuple[Tree, list[float]]]] = [[]]
    for size in range(1, most + 1):
        made.append([])
        for tree, row in ([(Tree(name=n), v) for n, v in names.items()] if size == 1 else (
                (Tree(way=way, left=a, right=b), _done_to(way, v, w))
                for left in range(1, size) for (a, v), (b, w) in itertools.product(
                    made[left], made[size - left]) for way in ways)):
            if row is None:
                continue
            if fits(row):
                return tree
            # (what gives the same as a shorter one is no new thing)
            if size < most and (key := tuple(f"{v:.9g}" for v in row)) not in seen:
                seen.add(key)
                made[size].append((tree, row))
    return None


def _done_to(way, a: list[float], b: list[float]) -> list[float] | None:
    try:
        row = [x + y if way is _ADD else x - y if way is _SUB else x * y if way is _MUL else x / y
               if way is _DIV else x ** y for x, y in zip(a, b, strict=True)]
    except _WRONG:
        return None
    return None if any(isinstance(v, complex) or abs(v) > 1e9 for v in row) else row


def _put(tree: Tree, given: Mapping[str, Sum]) -> Sum:
    if tree.way is None:
        return given[tree.name]
    a, b = _put(tree.left, given), _put(tree.right, given)
    if tree.way is _DIV:
        return times(a, raised(b, Fraction(-1)))
    if tree.way is _POW:
        return raised(a, as_number(b))
    return times(a, b) if tree.way is _MUL else plus(a, b, 1 if tree.way is _ADD else -1)


@lru_cache(maxsize=1)
@thinking.aside
def laws() -> dict[str, Tree]:
    """How fast what is made of two things grows, and each deed by itself: all found by trying."""
    some = [(math.sin, math.exp), (lambda x: x * x, math.log), (math.cos, lambda x: x ** 3),
            (math.exp, math.sqrt)]
    pairs = [(f, g, x) for (f, g), x in zip(some * 2, _PLACES * 2, strict=True)]
    f = [f(x) for f, _, x in pairs]
    g = [g(x) for _, g, x in pairs]
    df = [fast(f, x) for f, _, x in pairs]
    dg = [fast(g, x) for _, g, x in pairs]

    def made(how) -> list[float]:
        return [fast(lambda y, f=f, g=g: how(f(y), g(y)), x) for f, g, x in pairs]

    found = {
        "sum": _always({"df": df, "dg": dg}, made(lambda a, b: a + b), 2),
        "product": _always({"f": f, "g": g, "df": df, "dg": dg}, made(lambda a, b: a * b), 4),
        # (how fast the outer grows where the inner is, and how fast the inner)
        "upon": _always({"outer": [fast(f, g(x)) for f, g, x in pairs], "dg": dg},
                        [fast(lambda y, f=f, g=g: f(g(y)), x) for f, g, x in pairs], 2),
        "power": _always({"n": [2.0, 3.0, -1.0, 0.5], "u": list(_PLACES), "all": [
            x ** n for x, n in zip(_PLACES, (2, 3, -1, .5), strict=True)]}, [
                fast(lambda y, n=n: y ** n, x) for x, n in zip(_PLACES, (2, 3, -1, .5),
                                                             strict=True)], 3),
        "raised to": _always({"a": [2.0, 3.0, 5.0, 0.5], "ln a": [
            math.log(a) for a in (2, 3, 5, .5)], "all": [
                a ** x for x, a in zip(_PLACES, (2, 3, 5, .5), strict=True)]}, [
                    fast(lambda y, a=a: a ** y, x) for x, a in zip(
                        _PLACES, (2, 3, 5, .5), strict=True)], 2)}
    for deed, do in _DEEDS.items():
        places = _WITHIN if deed.startswith("undone") else _PLACES
        wanted = [fast(do, x) for x in places]
        plain = {"u": list(places), **{str(n): [float(n)] * 4 for n in (1, -1, 2)}}
        if not deed.startswith("undone"):
            found[deed] = _always(plain | {name: [other(x) for x in places] for name, other in (
                _DEEDS.items()) if not name.startswith("undone")}, wanted, 3, (*_WAYS, _POW))
            continue
        found[deed] = _always(plain | {"-1/2": [-0.5] * 4}, wanted, 4, (*_WAYS, _POW)) or _always(
            plain | {"-1/2": [-0.5] * 4}, wanted, 5, (*_WAYS, _POW))
    # (how much is gathered between two ends, by what so grew at each of them)
    ends = [(0.2, 0.9), (0.5, 1.4), (1.0, 2.0), (0.3, 0.7)]
    grown = [(math.cos, math.sin), (math.exp, math.exp), (lambda x: 1 / x, math.log),
             (lambda x: 3 * x * x, lambda x: x ** 3)]
    found["gathered"] = _always(
        {"at the first": [f(a) for (_, f), (a, _) in zip(grown, ends, strict=True)],
         "at the last": [f(b) for (_, f), (_, b) in zip(grown, ends, strict=True)]},
        [gathered(f, a, b) for (f, _), (a, b) in zip(grown, ends, strict=True)], 2)
    return found


def gathered(of: Callable[[float], float], a: float, b: float) -> float | None:
    """Cut into ever thinner strips, each as high as it is there: how much they come to together.

    The strips lie the closer the nearer to an end, so that an end where it is nothing does no harm.
    """
    if a == b:
        return 0.0
    if math.isinf(a) and math.isinf(b):
        halves = [gathered(of, a, 0.0), gathered(of, 0.0, b)] if a < b else [None]
        return None if None in halves else sum(halves)
    if math.isinf(a) or math.isinf(b):  # (the far end is brought near)
        way, near = (1, a) if math.isinf(b) else (-1, b)
        return gathered(lambda t: of(near + way * t / (1 - t)) / (1 - t) ** 2 if t < 1 else 0.0,
                        0.0, 1.0) if (b > a) else None
    half, last = (b - a) / 2, None
    for thin in (1 / 8, 1 / 16, 1 / 32, 1 / 64):
        so_far = 0.0
        for n in range(-round(3.2 / thin), round(3.2 / thin) + 1):
            far = math.pi / 2 * math.sinh(n * thin)
            short = 1 / (math.exp(abs(far)) * math.cosh(far))  # (from the nearer end)
            x = a + half * short if far < 0 else b - half * short
            wide = thin * math.pi / 2 * math.cosh(n * thin) / math.cosh(far) ** 2
            if x in {a, b}:
                continue
            try:
                so_far += of(x) * wide
            except _WRONG:
                return None
        so_far *= half
        if last is not None and abs(so_far - last) < 1e-9 * max(1.0, abs(so_far)):
            return so_far
        last = so_far
    return None


def between(a: Sum, first, last) -> Sum | float | None:
    """How much is gathered between two places: exactly, where what so grew is found."""
    ends = [float(e.replace("∞", "inf")) if isinstance(e, str) else worth(e, 0.0)
            for e in (first, last)]
    much = gathered(lambda x: worth(a, x), *ends)
    if much is None:
        return None
    if (known := recognised(much)) is not None:
        return known
    law, whole = laws().get("gathered"), had_grown(a)
    if law is None or whole is None or any(map(math.isinf, ends)):
        return much
    try:
        exact = _put(law, {"at the first": put(whole, first), "at the last": put(whole, last)})
        return exact if abs(worth(exact, 0.0) - much) < 1e-7 * max(1.0, abs(much)) else much
    except (*_WRONG, NotKnown):
        return much


@lru_cache(maxsize=2048)
def grows(a: Sum) -> Sum:
    """How fast, by what was found."""
    known = laws()

    def need(name: str) -> Tree:
        if (law := known.get(name)) is None:
            raise NotKnown(name)
        return law

    def one(base, power) -> Sum:
        if base == X:
            inner, outer = None, _put(need("power"), {
                "n": number(power), "u": _alone(X), "all": _alone(X, power)})
        elif base[0] == "a":
            inner, all_ = power, raised_to(base[1], power)
            log = number(1) if base[1] == _E else done("times raised", number(base[1]))
            outer = _put(need("raised to"), {"all": all_, "ln a": log, "a": number(
                base[1]) if base[1] != _E else _alone(("a", _E), number(1))})
        elif base[0] == "s" or power != 1:
            u = base[1] if base[0] == "s" else _alone(base)
            inner = u
            outer = _put(need("power"), {"n": number(power), "u": u, "all": raised(u, power)})
        elif base[0] == "f":
            u = inner = base[2]
            hand = {"u": u, "1": number(1), "-1": number(-1), "2": number(2),
                    "-1/2": number(Fraction(-1, 2))}
            tree = need(base[1])
            hand |= {n: done(n, u) for n in tree.names if n in _DEEDS}
            outer = _put(tree, hand)
        else:
            return ZERO
        return outer if inner is None else _put(need("upon"), {"outer": outer, "dg": grows(inner)})

    out = ZERO
    for m, c in a:
        so_far, quick = number(c), ZERO
        for base, power in m:
            f = _alone(base, power) if base[0] != "a" else raised_to(base[1], power)
            quick = _put(need("product"), {"f": so_far, "g": f, "df": quick, "dg": one(
                base, power) if _has_letter(f) else ZERO})
            so_far = times(so_far, f)
        out = _put(need("sum"), {"df": out, "dg": quick})
    if not alike(out, lambda x: fast(lambda y: worth(a, y), x)):
        raise NotKnown("it does not come out")
    return out


def alike(a: Sum, other: Callable[[float], float | None]) -> bool:
    seen = 0
    for x in (*_PLACES, *_WITHIN, *_BEYOND, 2.3, 3.7, 5.1, -0.6, -1.7):
        try:
            here, there = worth(a, x), other(x)
        except _WRONG:
            continue
        if there is None:
            continue
        if abs(here - there) > 1e-5 * max(1.0, abs(here)):
            return False
        seen += 1
    return seen > 2


@lru_cache(maxsize=512)
def had_grown(a: Sum, deep: int = 2) -> Sum | None:
    """Of what this is how fast it grows: looked for among what is made of the same parts."""
    parts = [number(1)]
    for base in _bases(a) | {X}:
        if base[0] == "f":
            u = base[2]
            parts += [done(d, u) for d in _DEEDS]
            if base[1] in {"tangent", "cotangent"}:
                parts += [done("times raised", done(d, u)) for d in ("sine", "cosine")]
    inner = {base[1] for base in _bases(a) if base[0] == "s"} | {_alone(X)}
    powers = {p for m, _ in a for b, p in m if b == X or b[0] == "s"}
    for u in inner:
        parts += [raised(u, p + n) for p in powers for n in (0, 1) if p + n]
        parts.append(done("times raised", u))
        shape = {m: c for m, c in u}
        low, high = shape.get((), 0), shape.get(((X, Fraction(2)),), 0)
        if len(shape) == 2 and low > 0 and high:  # («2 + 3x^2» is 2 times one and a square)
            wide = times(_alone(X), raised(number(abs(high) / low), Fraction(1, 2)))
            parts.append(done("undone tangent" if high > 0 else "undone sine", wide))
    for b, p in ((b, p) for m, _ in a for b, p in m if b[0] == "a"):
        log = number(1) if b[1] == _E else done("times raised", number(b[1]))
        parts.append(times(raised_to(b[1], p), raised(log, Fraction(-1))))
    parts += [times(_alone(X), p) for p in parts]
    parts = [p for p in dict.fromkeys(parts) if p and _has_letter(p)]
    out = ZERO
    places = where(a)
    for term in a:  # (a sum grows as its parts do)
        best = None
        for part in parts:
            try:
                quick = grows(part)
                rates = [worth((term,), x) / worth(quick, x) for x in places]
            except (*_WRONG, NotKnown):
                continue
            if max(rates) - min(rates) < 1e-6 * max(1e-6, abs(rates[0])) and (
                    much := recognised(rates[0])) is not None:
                best = times(much, part)
                break
        if best is None:
            best = _of_two(term, parts, places)
        if best is None and deep:
            best = _upon((term,), deep - 1) or _in_turn((term,), deep - 1)
        if best is None:
            return None
        out = plus(out, best)
    return out if alike(a, lambda x: fast(lambda y: worth(out, y), x)) else None


def _upon(a: Sum, deep: int) -> Sum | None:
    """«2x·e^(x^2)»: what is done upon x^2, times how fast that grows. So first the outer one."""
    for u in sorted(_inner(a), key=lambda u: (len(repr(u)), repr(u))):
        try:
            outer = _instead(times(a, raised(grows(u), Fraction(-1))), u)
            whole = None if outer is None or outer == a else had_grown(outer, deep)
        except (*_WRONG, NotKnown):
            continue
        if whole is not None:
            return put(whole, u)
    return None


def _in_turn(a: Sum, deep: int) -> Sum | None:
    """«x²·ln x»: a product grows by each of the two in turn, so one of them is done first."""
    (m, c), = a
    for base, power in m:
        one = _alone(base, power) if base[0] != "a" else raised_to(base[1], power)
        if base[0] not in "fx" or power < 1 or not _has_letter(one):
            continue
        try:
            rest = times(a, raised(one, Fraction(-1)))
            whole = had_grown(rest, 0) if rest else None
            left = whole and had_grown(times(whole, grows(one)), deep)
        except (*_WRONG, NotKnown):
            continue
        if left:
            return plus(times(whole, one), left, -1)
    return None


def _inner(a: Sum) -> set[Sum]:
    out = set()
    for m, _ in a:
        for base, power in m:
            more = [p for p in (*base[1:], power) if isinstance(p, tuple)]
            for u in more:
                out |= {u, *_inner(u)}
            if base[0] in "af":
                out.add(raised_to(base[1], power) if base[0] == "a" else _alone(base))
    return {u for u in out if _has_letter(u) and u != _alone(X)}


def _instead(a: Sum, u: Sum) -> Sum | None:
    """The same with a letter where u was, if nothing else of the old letter is left."""
    if a == u:
        return _alone(X)
    if not _has_letter(a):
        return a
    single = u[0][0][0] if len(u) == 1 and u[0][1] == 1 and len(u[0][0]) == 1 else None
    out = ZERO
    for m, c in a:
        one = number(c)
        for base, power in m:
            f = _alone(base, power) if base[0] != "a" else raised_to(base[1], power)
            if not _has_letter(f):
                put_ = f
            elif f == u:
                put_ = _alone(X)
            elif single and base == single[0] and base[0] != "a":
                put_ = raised(_alone(X), power / single[1])
            elif base[0] == "x":
                return None
            else:
                inner = _instead(power if base[0] == "a" else base[-1], u)
                if inner is None:
                    return None
                put_ = raised_to(base[1], inner) if base[0] == "a" else raised(
                    inner if base[0] == "s" else done(base[1], inner), power)
            one = times(one, put_)
        out = plus(out, one)
    return out


def _of_two(term, parts: list[Sum], places) -> Sum | None:
    """«x·e^x» is how fast x·e^x - e^x grows."""
    fits = []
    for part in parts:
        try:
            fits.append((part, [worth(grows(part), x) for x in places]))
        except (*_WRONG, NotKnown):
            continue
    want = [worth((term,), x) for x in places]
    for (one, a), (two, b) in itertools.combinations(fits, 2):
        by = a[0] * b[1] - a[1] * b[0]
        if abs(by) < 1e-9:
            continue
        p, q = (want[0] * b[1] - want[1] * b[0]) / by, (a[0] * want[1] - a[1] * want[0]) / by
        if all(abs(p * a[i] + q * b[i] - want[i]) < 1e-7 for i in (2, 3)) and (
                m := recognised(p)) is not None and (n := recognised(q)) is not None:
            return plus(times(m, one), times(n, two))
    return None


# --- reading and telling ------------------------------------------------------------


def _path() -> Path:
    return shares._LESSONS / "smooth.txt"


def names() -> dict[str, str]:
    """«sin» and the like, each with its deed."""
    try:
        return _learnt(_path(), _path().stat().st_mtime_ns)
    except OSError:
        return {}


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> dict[str, str]:
    lines: dict[str, list] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line[:1] != "#" and (said := re.fullmatch(r"\s*([^\W\d_]+)\((.+)\) = (.+)", line)):
            lines.setdefault(said[1], []).append((said[2], said[3]))
    return named_by(lines)


def named_by(lines: Mapping[str, Iterable[tuple[str, str]]]) -> dict[str, str]:
    found = {}
    for name, shown in lines.items():
        cases = [(worth(read(a, {}), 0.0), worth(read(b, {}), 0.0)) for a, b in shown]
        fit = []
        for deed, do in _DEEDS.items():
            try:
                if all(abs(do(a) - b) < 1e-9 for a, b in cases):
                    fit.append(deed)
            except _WRONG:
                continue
        if len(cases) > 1 and len(fit) == 1:
            found[name] = fit[0]
    return found


_BARE = re.compile(r"\d*(?:[.,]\d+)?\s*[a-zπх]?(?:\^(?:\d+|\([^()]*\)))?(?:/\d+(?![a-z]))?")


def bracketed(text: str, known: Mapping[str, str]) -> str:
    """«5lnx», «sin3x», «sin^2 x»: what the deed is done upon stands in brackets."""
    text = re.sub(r"(?<![^\W\d_])пи(?![^\W\d_])", _PI, text)
    text = re.sub(r"(\d+)\s*°", r"(\1*π/180)", text)
    text = re.sub(r"(?<=\d)\s*π|π(?=[a-z])", lambda m: "*π" if m.end() < len(text) and not text[
        m.end()].isalpha() or m.end() == len(text) else "*π*" if m[0] != _PI or text[
            m.start() - 1:m.start()].isdecimal() else "π*", text)
    text = re.sub(r"(?<![^\W\d_])sqrt(?=\s*\()", "√", text)
    if not known:
        return text
    name = "|".join(sorted(map(re.escape, known), key=len, reverse=True))
    start = re.compile(rf"(?<![^\W\d_])({name})(?![^\W\d_]{{2}})(?:\s*\^\s*(\d+))?\s*")
    out, at = [], 0
    while (met := start.search(text, at)) is not None:
        end, to = met.end(), met.end()
        if text[end:end + 1] == "(":
            depth = 0
            while to < len(text):
                depth += {"(": 1, ")": -1}.get(text[to], 0)
                to += 1
                if not depth:
                    break
            inner = text[end + 1:to - 1]
        elif start.match(text, end):
            put = bracketed(text[end:], known)
            depth = to = 0
            while to < len(put):
                depth += {"(": 1, ")": -1}.get(put[to], 0)
                to += 1
                if not depth:
                    break
            out += [text[at:met.start()], f"({met[1]} ({put[:to]}))"]
            text, at = put, to
            continue
        else:
            run = _BARE.match(text, end)
            inner, to = run[0], run.end()
            if not inner.strip():
                out.append(text[at:end])
                at = end
                continue
        put = f"({met[1]} ({bracketed(inner, known)}))"
        out += [text[at:met.start()], f"({put}^{met[2]})" if met[2] else put]
        at = to
    return "".join([*out, text[at:]])


@lru_cache(maxsize=8)
def _signs(called: tuple[str, ...]) -> shares.Signs:
    """The signs that were learnt, and the names of the deeds among them."""
    base = shares.lesson().signs
    more = {((n.casefold(),), "before"): shares.Sign("before", _MUL, Fraction(2)) for n in called}
    more[(_PI,), "alone"] = shares.Sign("alone")
    return replace(base, known={**base.known, **more}, pairs=[])


def read(text: str, known: Mapping[str, str], letter: str = "x") -> Sum:
    line = shares.tokens(bracketed(text, known))
    return of_tokens(line, known, letter)


def of_tokens(line, known: Mapping[str, str], letter: str) -> Sum:
    line = [replace(t, key=t.text.casefold()) if t.text in known else t for t in line]
    return _of(_signs(tuple(sorted(known))).tree(line), known, letter)


def _of(node: shares.Node, known: Mapping[str, str], letter: str) -> Sum:
    if node.letter:
        if node.letter == letter:
            return _alone(X)
        if node.letter == _E:
            return _alone(("a", _E), number(1))
        raise NotKnown(node.letter)
    if node.sign is None:
        if node.name == (_PI,):
            return _alone(("k", _PI))
        if node.value is None:
            raise NotKnown(str(node.name))
        return number(node.value)
    left = _of(node.left, known, letter)
    deed = {(n.casefold(),): d for n, d in known.items()}.get(node.sign)
    if node.place == "before" and deed:
        return done(deed, left)
    sign = shares.lesson().signs.known.get((node.sign, node.place))
    if sign is None or sign.way not in shares.SIGN_WAYS:
        raise NotKnown(str(node.sign))
    if node.place == "between":
        a, b = left, _of(node.right, known, letter)
    else:
        a, b = (number(sign.other), left) if sign.on_left else (left, number(sign.other))
    i = shares.SIGN_WAYS.index(sign.way)
    if i < 2:
        return plus(a, b, -1 if i else 1)
    if i == 2:
        return times(a, b)
    if i == 3:
        return times(a, raised(b, Fraction(-1)))
    if (n := as_number(b)) is not None:
        return raised(a, n if i == 4 else 1 / n)
    if i == 4 and (n := as_number(a)) is not None and n > 0:
        return raised_to(n, b)
    if i == 4 and a == _alone(("a", _E), number(1)):
        return raised_to(_E, b)
    if i == 4:  # (any power is one of e)
        return raised_to(_E, times(b, done("times raised", a)))
    raise NotKnown("such a power")


def told(a: Sum, letter: str = "x", called: Mapping[str, str] | None = None) -> str:
    name = {}
    for word, deed in (called if called is not None else names()).items():
        name.setdefault(deed, word)

    def row(a: Sum) -> str:
        def first(term):
            return -max((float(p) for b, p in term[0] if b == X), default=0.0), repr(term)

        said = ""
        for m, c in sorted(a, key=first):
            one = part(m, abs(c))
            said += (" - " if c < 0 else " + ") + one if said else ("-" if c < 0 else "") + one
        return said or "0"

    def part(m, c: Fraction) -> str:
        up, down = [], []
        for base, power in sorted(m, key=lambda f: (("n", "k", "x", "s", "a", "f").index(
                f[0][0]), repr(f))):
            if base[0] == "a":
                much = as_number(power)
                if much is not None and much < 0:
                    down.append(tower(base[1], number(-much)))
                else:
                    up.append(tower(base[1], power))
            else:
                (up if power > 0 else down).append(factor(base, abs(power)))
        top = "" if c.numerator == 1 and up else str(c.numerator)
        for u in up:  # («2^x*ln(2)», and «3xcos(x)» as people write)
            apart = u[0].isdigit() or re.search(r"\^[^*]*$|[^\W\d]$|\)$", top)
            top += ("*" if top and apart else "") + u
        low = ([str(c.denominator)] if c.denominator > 1 else []) + down
        return top + (f"/{low[0]}" if len(low) == 1 else f"/({'*'.join(low)})" if low else "")

    def tower(base, power: Sum) -> str:
        said = row(power)
        return str(base) if said == "1" else f"{base}^{said}" if re.fullmatch(
            r"\w", said) else f"{base}^({said})"

    def factor(base, power: Fraction) -> str:
        if base[0] == "f":
            return f"{name[base[1]]}{'' if power == 1 else f'^{power}'}({row(base[2])})"
        said = letter if base == X else _PI if base[0] == "k" else str(base[1]) if (
            base[0] == "n") else f"({row(base[1])})"
        if power == Fraction(1, 2):
            return f"√{said}"
        return said if power == 1 else f"{said}^{power}" if power.denominator == 1 else (
            f"{said}^({power})")

    return row(a)
