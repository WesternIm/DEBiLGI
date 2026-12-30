"""The same formula said shorter, or as a product («(a² - 4)/(6a - 3a²)» is «-(a + 2)/(3a)»).

No rule per kind of formula is written here. A formula is brought to one sum of products over
another (a sine of a sum is taken apart into sines and cosines of single letters), what is common
to both is taken out, and of the ways to write what is left the shortest is said. Where there are
sines, short formulas are tried until one is the same for whatever the letters are. Whatever comes
out is held against the formula as it was told, at numbers taken at random. Which words ask for
the shortest and which for a product is learnt from a lesson (``shorter.txt``).
"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache, reduce
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import holds, shares, smooth
from debilgi.reckoning.shares import NotKnown

Mono = tuple  # ((atom, how many times), …), the atoms in order
Poly = dict  # {Mono: Fraction}
_WRONG = (ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError)
_MOST = 400  # so many products in one sum at most
_ONE = Fraction(1)
_HALF = Fraction(1, 2)


# --- sums of products -----------------------------------------------------------------------------


def _number(n) -> Poly:
    return {(): Fraction(n)} if n else {}


def _atom(atom: tuple, times=_ONE) -> Poly:
    return {((atom, Fraction(times)),): _ONE}


def _plus(a: Poly, b: Poly, by=1) -> Poly:
    out = dict(a)
    for m, c in b.items():
        if much := out.get(m, 0) + by * c:
            out[m] = much
        else:
            out.pop(m, None)
    return out


def _times(a: Poly, b: Poly) -> Poly:
    if len(a) * len(b) > _MOST * 20:
        raise NotKnown("too long")
    out: Poly = {}
    for (m, c), (n, d) in itertools.product(a.items(), b.items()):
        held = dict(m)
        for atom, times in n:
            held[atom] = held.get(atom, 0) + times
        for made, much in _settled(held, c * d):
            if total := out.get(made, 0) + much:
                out[made] = total
            else:
                out.pop(made, None)
    return out


def _settled(held: dict, much: Fraction) -> Iterator[tuple[Mono, Fraction]]:
    """A root of a number gives out what is whole in it; a sine squared is one less a cosine."""
    for atom, times in list(held.items()):
        if atom[0] == "root":
            whole = math.floor(times)
            much *= Fraction(atom[1]) ** whole
            held[atom] = times - whole
        if not held[atom]:
            del held[atom]
    square = next((a for a, n in held.items() if a[0] == "sin" and n >= 2), None)
    if square is None:
        yield tuple(sorted(held.items())), much
        return
    held[square] -= 2
    if not held[square]:
        del held[square]
    other = ("cos", square[1])
    yield from _settled(dict(held), much)
    yield from _settled({**held, other: held.get(other, 0) + 2}, -much)


def _power(a: Poly, n: int) -> Poly:
    if n > 12 and len(a) > 1:
        raise NotKnown("too high")
    out = _number(1)
    for _ in range(n):
        out = _times(out, a)
    return out


def _mono_power(m: Mono, c: Fraction, power: Fraction) -> Poly:
    out = {((atom, times * power),): _ONE for atom, times in m}
    made = _rooted(c, power)
    for one, much in out.items():
        made = _times(made, {one: much})
    return made


def _rooted(c: Fraction, power: Fraction) -> Poly:
    if power.denominator == 1:
        return _number(c ** int(power))
    if c < 0:
        if power.denominator % 2 == 0:
            raise ValueError("no such root")
        return {m: v * (-1) ** power.numerator for m, v in _rooted(-c, power).items()}
    out = _number(1)
    for n, by in ((c.numerator, 1), (c.denominator, -1)):
        for prime, times in _primes(n):
            out = _times(out, _atom(("root", prime), times * power * by))
    return out


def _primes(n: int) -> list[tuple[int, int]]:
    if n > 10 ** 10:
        raise NotKnown("too big")
    out, p = [], 2
    while p * p <= n:
        times = 0
        while n % p == 0:
            n, times = n // p, times + 1
        if times:
            out.append((p, times))
        p += 1
    return [*out, (n, 1)] if n > 1 else out


# --- one over another -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Over:
    top: Poly
    under: Poly = field(default_factory=lambda: _number(1))

    def plus(self, other: Over, by: int = 1) -> Over:
        if self.under == other.under:
            return Over(_plus(self.top, other.top, by), self.under).less()
        return Over(_plus(_times(self.top, other.under), _times(other.top, self.under), by),
                    _times(self.under, other.under)).less()

    def times(self, other: Over) -> Over:
        return Over(_times(self.top, other.top), _times(self.under, other.under)).less()

    def turned(self) -> Over:
        if not self.top:
            raise ZeroDivisionError
        return Over(self.under, self.top)

    def raised(self, power: Fraction) -> Over:
        if power < 0:
            return self.turned().raised(-power)
        if power.denominator == 1:
            return Over(_power(self.top, int(power)), _power(self.under, int(power)))
        return Over(_root(self.top, power), _root(self.under, power)).less()

    def number(self) -> Fraction | None:
        if set(self.top) <= {()} and set(self.under) == {()}:
            return self.top.get((), Fraction(0)) / self.under[()]
        return None

    def less(self) -> Over:
        """What is common to both taken out."""
        top, under = self.top, self.under
        if not under:
            raise ZeroDivisionError
        if not top:
            return Over({})
        for atom in {a for m in under for a, _ in m if a[0] == "root"}:
            if all(dict(m).get(atom, 0) in {0, _HALF} for m in under):  # (no root underneath)
                other = {m: -c if atom in dict(m) else c for m, c in under.items()}
                if len(under) == 1:
                    other = _atom(atom, _HALF)
                top, under = _times(top, other), _times(under, other)
        if not under:
            raise ZeroDivisionError
        low = _lowest(top, under)
        top, under = (_times(p, {low: _ONE}) for p in (top, under))
        if len(under) > 1 and len(top) > 1:
            common = _common(top, under)
            if len(common) > 1:
                top, under = _divided(top, common), _divided(under, common)
        first = under[max(under, key=_order)]
        return Over({m: c / first for m, c in top.items()},
                    {m: c / first for m, c in under.items()})


def _lowest(*polys: Poly) -> Mono:
    """What to multiply by so that no atom stands to a power below nothing, nor in every place."""
    every = [dict(m) for p in polys for m in p]
    return tuple((a, -low) for a in sorted({a for m in every for a in m}) if (
        low := min(m.get(a, 0) for m in every)) and a[0] != "root")


def _order(m: Mono):
    return sum((n for a, n in m if a[0] != "root"), Fraction(0)), [
        (-ord(a[-1][0]) if isinstance(a[-1], str) else 0, n) for a, n in m]


def _root(a: Poly, power: Fraction) -> Poly:
    if len(a) == 1:
        (m, c), = a.items()
        return _mono_power(m, c, power)
    if power.denominator == 2 and set(x for m in a for x, _ in m if x[0] != "root") == set():
        return _power(_of_two(a), power.numerator)
    parts, much = _parts(a)
    if any(n % power.denominator for _, n in parts):
        raise NotKnown("a root of a sum")
    out = _rooted(much, power)
    for part, n in parts:
        out = _times(out, _power(part, int(n * power)))
    return out


def _of_two(a: Poly) -> Poly:
    """«√(19 - 8√3)» is «4 - √3»."""
    plain, rest = a.get((), Fraction(0)), {m: c for m, c in a.items() if m}
    square = _times(rest, rest)
    if len(rest) != 1 or set(square) != {()} or plain <= 0:
        raise NotKnown("a root of a sum")
    inner = _rooted(plain * plain - square[()], _HALF)
    if set(inner) - {()}:
        raise NotKnown("a root of a sum")
    root = inner.get((), Fraction(0))
    return _plus(_rooted((plain + root) / 2, _HALF), _rooted((plain - root) / 2, _HALF),
                 1 if next(iter(rest.values())) > 0 else -1)


# --- what is common, and what it is made of -------------------------------------------------------


def _by(p: Poly, atom: tuple) -> dict[Fraction, Poly]:
    """The same as a sum by the powers of one atom."""
    out: dict = {}
    for m, c in p.items():
        out.setdefault(dict(m).get(atom, Fraction(0)), {})[
            tuple(x for x in m if x[0] != atom)] = c
    return out


def _divided(a: Poly, b: Poly) -> Poly:
    """Without anything left over."""
    if len(b) == 1:
        (m, c), = b.items()
        return _times(a, {tuple((x, -n) for x, n in m): 1 / c})
    atoms = sorted({x for p in (a, b) for m in p for x, _ in m})

    def lead(m: Mono):
        held = dict(m)
        return [held.get(x, 0) for x in atoms]

    out, first = {}, max(b, key=lead)
    for _ in range(_MOST):
        if not a:
            return out
        at = max(a, key=lead)
        held = dict(at)
        for atom, n in first:
            held[atom] = held.get(atom, 0) - n
        if any(n < 0 for n in held.values()):
            break
        one = {tuple(sorted((x, n) for x, n in held.items() if n)): a[at] / b[first]}
        out = _plus(out, one)
        a = _plus(a, _flat(one, b), -1)
    raise ArithmeticError("it does not go into it")


def _flat(a: Poly, b: Poly) -> Poly:
    """Times, each atom by itself (a sine squared stays so)."""
    out: Poly = {}
    for (m, c), (n, d) in itertools.product(a.items(), b.items()):
        held = dict(m)
        for atom, times in n:
            held[atom] = held.get(atom, 0) + times
        made = tuple(sorted((x, k) for x, k in held.items() if k))
        out = _plus(out, {made: c * d})
    return out


def _common(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return a or b
    atoms = sorted({x for p in (a, b) for m in p for x, _ in m})
    shared = [x for x in atoms if all(any(x in dict(m) for m in p) for p in (a, b))]
    alone = [x for x in atoms if x not in shared]
    for x in alone:  # (what only one of them has must stand by common things in the other)
        if x in {y for m in a for y, _ in m}:
            a = reduce(_common, _by(a, x).values())
        else:
            b = reduce(_common, _by(b, x).values())
    if len(a) == 1 or len(b) == 1 or not shared:
        every = [dict(m) for p in (a, b) for m in p]
        return {tuple((x, low) for x in atoms if (
            low := min(m.get(x, 0) for m in every)) > 0): _ONE}
    x = shared[0]
    in_a, in_b = (reduce(_common, _by(p, x).values()) for p in (a, b))
    outside = _common(in_a, in_b)
    a, b = _divided(a, in_a), _divided(b, in_b)
    for _ in range(200):
        if not thinking.goes_on():
            raise NotKnown("no time")
        up, down = _by(a, x), _by(b, x)
        if max(up) < max(down):
            a, b, up, down = b, a, down, up
        if max(down) == 0:
            return outside if b else _flat(outside, a)
        gap = max(up) - max(down)
        a = _plus(_flat(a, down[max(down)]), _flat(
            _flat(b, up[max(up)]), _atom(x, gap) if gap else _number(1)), -1)
        if not a:
            return _flat(outside, _even(_divided(b, reduce(_common, down.values()))))
        a = _even(_divided(a, reduce(_common, _by(a, x).values())))
        if len(a) > _MOST:
            raise NotKnown("too long")
    raise NotKnown("no end")


def _even(p: Poly) -> Poly:
    """With small whole numbers before each product, the first one above nothing."""
    low = math.lcm(*(c.denominator for c in p.values()))
    by = Fraction(low, math.gcd(*(int(c * low) for c in p.values())))
    if p[max(p, key=_order)] < 0:
        by = -by
    return {m: c * by for m, c in p.items()}


def _slope(p: Poly, atom: tuple) -> Poly:
    out: Poly = {}
    for n, rest in _by(p, atom).items():
        if n:
            out = _plus(out, _flat(rest, {((atom, n - 1),) if n != 1 else (): n}))
    return out


def _parts(p: Poly) -> tuple[list[tuple[Poly, int]], Fraction]:
    """What multiplied together gives it, each with how many times, and the number before all."""
    if not p:
        raise NotKnown("nothing")
    low = _lowest(p)
    out = [({((a, _ONE),): _ONE}, -n) for a, n in low]
    p = _times(p, {low: _ONE})
    whole = _even(p)
    much = next(iter(p.values())) / next(iter(whole.values()))
    if len(whole) == 1:
        return out, much * whole.get((), _ONE)
    todo, done = [whole], []
    while todo:
        one = todo.pop()
        if (two := _in_two(one)) is None:
            done.append(one)
        else:
            todo += [t for t in map(_even, two) if set(t) != {()}]
    counted: list = []
    for one in done:
        for i, (held, n) in enumerate(counted):
            if held == one:
                counted[i] = held, n + 1
                break
        else:
            counted.append((one, 1))
    made = _number(1)
    for part, n in counted:
        made = _times(made, _power(part, n))
    much *= whole[max(whole, key=_order)] / made[max(made, key=_order)]
    return [*out, *sorted(counted, key=lambda one: len(one[0]))], much


def _in_two(p: Poly) -> tuple[Poly, Poly] | None:
    atoms = sorted({a for m in p for a, _ in m})
    if any(n != int(n) for m in p for _, n in m) or any(a[0] == "root" for a in atoms):
        return None
    for x in atoms:
        inside = reduce(_common, _by(p, x).values())
        if len(inside) > 1:
            return inside, _divided(p, inside)
        if len(again := _common(p, _slope(p, x))) > 1:
            return again, _divided(p, again)
    for x in atoms:
        by = _by(p, x)
        if max(by) == 2:
            a, b, c = by[2], by.get(1, {}), by.get(0, {})
            under = _plus(_times(b, b), _times(a, c), -4)
            try:
                root = _root(under, _HALF) if under else {}
            except (NotKnown, *_WRONG):
                continue
            if any(y[0] == "root" for m in root for y, _ in m):
                if len(atoms) > 1:
                    continue
                line = _plus(_flat(_flat(a, _number(2)), _atom(x)), b)
                return _plus(line, root), _plus(line, root, -1)
            line = _plus(_flat(_flat(a, _number(2)), _atom(x)), _plus(b, root, -1))
            line = _divided(line, reduce(_common, _by(line, x).values()))
            return line, _divided(p, _even(line))
        if len(atoms) <= 2 and max(by) > 2:
            other = next((y for y in atoms if y != x), None)
            if other and len({sum(n for _, n in m) for m in p}) != 1:
                continue
            row = {int(n): sum(rest.values()) for n, rest in by.items()}
            if any(c.denominator != 1 for c in row.values()) or 0 not in row:
                continue
            for a, b in itertools.product(_divisors(row[0]), _divisors(row[max(row)])):
                for at in (Fraction(a, b), Fraction(-a, b)):
                    if not sum(c * at ** n for n, c in row.items()):
                        line = _plus(_flat(_atom(x), _number(at.denominator)), _flat(
                            _atom(other) if other else _number(1), _number(at.numerator)), -1)
                        return line, _divided(p, line)
    return None


def _divisors(n: Fraction) -> list[int]:
    n = abs(int(n))
    if n > 10 ** 6:
        raise NotKnown("too big")
    return [d for d in range(1, n + 1) if n % d == 0]


# --- the formula as it was told -------------------------------------------------------------------


class _Finer(Exception):
    """An angle is a part of a letter: the letter is to be measured in such parts."""


@dataclass
class _Reader:
    deeds: Mapping[tuple, str]
    parts: dict[str, int] = field(default_factory=dict)

    def of(self, node: shares.Node) -> Over:
        if node.letter:
            return Over(_atom(("let", node.letter)))
        if node.sign is None:
            if node.name == ("π",):
                return Over(_atom(("let", "π")))
            if node.value is None:
                raise NotKnown(str(node.name))
            return Over(_number(node.value))
        left = self.of(node.left)
        if node.place == "before" and node.sign in self.deeds:
            return self.done(self.deeds[node.sign], left)
        sign = shares.lesson().signs.known.get((node.sign, node.place))
        if sign is None or sign.way not in shares.SIGN_WAYS:
            raise NotKnown(str(node.sign))
        if node.place == "between":
            one, two = left, self.of(node.right)
        else:
            one, two = left, Over(_number(sign.other))
            if sign.on_left:
                one, two = two, one
        way = shares.SIGN_WAYS.index(sign.way)
        if way < 2:
            return one.plus(two, (1, -1)[way])
        if way < 4:
            return one.times(two if way == 2 else two.turned())
        if way > 5:
            raise NotKnown(str(node.sign))
        return self.raised(one, two if way == 4 else two.turned())

    def raised(self, one: Over, two: Over) -> Over:
        if (power := two.number()) is not None:
            if not one.top and power > 0:
                return one
            return one.raised(power)
        base = one.number()
        if base is None or base <= 0 or set(two.under) != {()}:
            raise NotKnown("such a power")
        out = Over(_number(1))
        for m, c in two.top.items():
            c /= two.under[()]
            if not m:
                out = out.times(Over(_number(base)).raised(c))
                continue
            if len(m) != 1 or m[0][1] != 1 or m[0][0][0] != "let":
                raise NotKnown("such a power")
            for n, by in ((base.numerator, 1), (base.denominator, -1)):
                for prime, times in _primes(n):
                    out = out.times(Over(_atom(("pow", prime, m[0][0][1]), times * by * c)))
        return out

    def done(self, deed: str, of: Over) -> Over:
        if deed not in {"sine", "cosine", "tangent", "cotangent"} or set(of.under) != {()}:
            raise NotKnown(deed)
        cos, sin = _number(1), {}
        for m, c in of.top.items():
            c /= of.under[()]
            if len(m) != 1 or m[0][0][0] != "let" or m[0][1] != 1:
                raise NotKnown("such an angle")
            letter = m[0][0][1]
            if letter == "π":
                more = _right(c)
            else:
                c *= self.parts.get(letter, 1)
                if c.denominator != 1:
                    self.parts[letter] = self.parts.get(letter, 1) * c.denominator
                    raise _Finer
                more = _many(int(c), letter)
            cos, sin = (_plus(_times(cos, more[0]), _times(sin, more[1]), -1),
                        _plus(_times(sin, more[0]), _times(cos, more[1])))
        top, under = {"sine": (sin, _number(1)), "cosine": (cos, _number(1)),
                      "tangent": (sin, cos), "cotangent": (cos, sin)}[deed]
        return Over(top, under).less()


def _many(n: int, letter: str) -> tuple[Poly, Poly]:
    if abs(n) > 8:
        raise NotKnown("so many times")
    one = _atom(("cos", letter)), _atom(("sin", letter))
    cos, sin = _number(1), {}
    for _ in range(abs(n)):
        cos, sin = (_plus(_times(cos, one[0]), _times(sin, one[1]), -1),
                    _plus(_times(sin, one[0]), _times(cos, one[1])))
    return cos, {m: c if n > 0 else -c for m, c in sin.items()}


def _right(parts: Fraction) -> tuple[Poly, Poly]:
    """The cosine and the sine of so many π."""
    def cosine(p: Fraction) -> Poly:
        p = abs(p) % 2
        p = min(p, 2 - p)
        if p > _HALF:
            return {m: -c for m, c in cosine(1 - p).items()}
        known = {Fraction(0): (1, 1), Fraction(1, 6): (_HALF, 3), Fraction(1, 4): (_HALF, 2),
                 Fraction(1, 3): (_HALF, 1), _HALF: (0, 1)}.get(p)
        if known is None:
            raise NotKnown("such an angle")
        return _times(_number(known[0]), _rooted(Fraction(known[1]), _HALF))
    return cosine(parts), cosine(parts - _HALF)


# --- how it is written ----------------------------------------------------------------------------


def _said_mono(m: Mono, much: Fraction) -> str:
    up, down = [], []
    under_root = math.prod(a[1] for a, n in m if a[0] == "root" and n == _HALF)
    if under_root != 1:  # (√2 times √5 is √10)
        m = (*(x for x in m if x[0][0] != "root" or x[1] != _HALF),
             (("root", under_root), _HALF))
    for atom, n in sorted(m, key=lambda one: (one[0][0] != "root", one[0][0] in {
            "sin", "cos"}, str(one[0][-1]))):
        if atom[0] == "pow":
            by = "" if abs(n) == 1 else shares.told(abs(n))
            (up if n > 0 else down).append(f"{atom[1]}^{f'({by}{atom[2]})' if by else atom[2]}")
            continue
        name = str(atom[1]) if atom[0] in {"let", "root"} else ""
        k = abs(n)
        if not name:
            raise NotKnown("a sine by itself")
        said = name if k == 1 else f"√{name}" if k == _HALF else f"{name}^{k}" if (
            k.denominator == 1) else f"{name}^({k})"
        (up if n > 0 else down).append(said)
    if much.denominator != 1:
        down.insert(0, str(much.denominator))
    if much.numerator != 1 or not up:
        up.insert(0, str(abs(much.numerator)))

    def row(of):
        return "".join(f"*{b}" if a and (a[-1:].isdigit() and b[:1].isdigit()) else b
                       for a, b in itertools.pairwise(["", *of]))
    return row(up) + (f"/{row(down)}" if len(down) == 1 and len(row(down)) == 1 or (
        row(down).isdigit()) else f"/({row(down)})" if down else "")


def _said_poly(p: Poly) -> str:
    out, row = "", sorted(p, key=_order, reverse=True)
    if row and p[row[0]] < 0:
        first = next((m for m in row if p[m] > 0), row[0])
        row.sort(key=lambda m: m != first)  # («12 - 3x»)
    for m in row:
        c = p[m]
        out += (" + " if c > 0 else " - ") if out else ("-" if c < 0 else "")
        out += _said_mono(m, abs(c))
    return out or "0"


def _said_product(p: Poly) -> tuple[str, str, int]:
    """The sign, the product, and how many things are multiplied in it."""
    parts, much = _parts(p)
    front = {m: c for part, n in parts if len(part) == 1 for m, c in (
        (tuple((a, k * n) for a, k in next(iter(part))), _ONE),)}
    before = _times(_number(abs(much)), reduce(_times, ({m: c} for m, c in front.items()),
                                               _number(1)))
    (m, c), = before.items()
    rest = [f"({_said_poly(part)}){f'^{n}' if n != 1 else ''}" for part, n in parts
            if len(part) > 1]
    first = "" if m == () and c == 1 and rest else _said_mono(m, c)
    return "-" if much < 0 else "", first + "".join(rest), len(rest) + bool(first and m)


def _ways(o: Over) -> Iterator[tuple[str, bool]]:
    """How it can be written, and whether that is a product."""
    if set(o.under) == {()}:
        whole = {m: c / o.under[()] for m, c in o.top.items()}
        yield _said_poly(whole), False
        if len(whole) > 1:
            by, said, many = _said_product(whole)
            yield by + said, many > 1
        return
    top, under = _even_both(o)
    sign, below, many = _said_product(under)
    if len(under) == 1:
        below = below if len(below) == 1 or below.isdigit() else f"({below})"
    elif many > 1:
        below = f"({below})"
    for up in {_said_poly(top) if len(top) == 1 else f"({_said_poly(top)})",
               "".join(_said_product(top)[:2])}:
        minus = "-" if sign else ""
        if minus and up.startswith("-"):
            up, minus = up[1:], ""
        yield f"{minus}{up}/{below}", False
    if sign and len(top) > 1:
        yield f"({_said_poly({m: -c for m, c in top.items()})})/{below}", False


def _even_both(o: Over) -> tuple[Poly, Poly]:
    low = math.lcm(*(c.denominator for p in (o.top, o.under) for c in p.values()))
    by = Fraction(low, math.gcd(*(int(c * low) for p in (o.top, o.under) for c in p.values())))
    return tuple({m: c * by for m, c in p.items()} for p in (o.top, o.under))


# --- the same, whatever the letters are -----------------------------------------------------------


def _worth(node: shares.Node, deeds: Mapping, at: Mapping[str, float]) -> float:
    """As it stands: nothing is made shorter."""
    if node.letter:
        return at[node.letter]
    if node.sign is None:
        if node.name == ("π",):
            return math.pi
        if node.value is None:
            raise NotKnown(str(node.name))
        return float(node.value)
    left = _worth(node.left, deeds, at)
    if node.place == "before" and node.sign in deeds:
        return smooth._DEEDS[deeds[node.sign]](left)
    sign = shares.lesson().signs.known.get((node.sign, node.place))
    if sign is None or sign.way not in shares.SIGN_WAYS[:6]:
        raise NotKnown(str(node.sign))
    one, two = left, _worth(node.right, deeds, at) if node.place == "between" else float(sign.other)
    if node.place != "between" and sign.on_left:
        one, two = two, one
    way = shares.SIGN_WAYS.index(sign.way)
    return (one + two if way == 0 else one - two if way == 1 else one * two if way == 2 else
            one / two if way == 3 else holds._raised(one, two if way == 4 else 1 / two))


@dataclass(frozen=True)
class Told:
    node: shares.Node
    deeds: Mapping
    letters: tuple[str, ...]

    def points(self) -> list[tuple[dict, float]]:
        any_of, out = random.Random(7), []
        for n in range(60):
            at = {x: any_of.uniform(0.2, 1.4) * (1 if n % 3 else any_of.choice((3, -2)))
                  for x in self.letters}
            try:
                much = _worth(self.node, self.deeds, at)
            except _WRONG:
                continue
            if math.isfinite(much) and abs(much) < 1e7:
                out.append((at, much))
            if len(out) == 14:
                break
        return out


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-7 * max(1.0, abs(a), abs(b))


def _short_with_sines(told: Told, points, names: Mapping[str, str]) -> str | None:
    """Short formulas with sines tried one after another, the shortest first."""
    called: dict = {}
    for name, deed in names.items():
        called.setdefault(deed, name)
    angles = [({x: k}, f"{k if k != 1 else ''}{x}") for x in told.letters for k in (1, 2, 3, 4)]
    angles += [({x: _HALF}, f"({x}/2)") for x in told.letters]
    angles += [({a: 1, b: by}, f"({a} {'+' if by > 0 else '-'} {b})")
               for a, b in itertools.combinations(told.letters, 2) for by in (1, -1)]
    single = []
    for deed in ("sine", "cosine", "tangent", "cotangent"):
        for angle, said in angles:
            for n in (1, 2, -1, -2):
                row = []
                for at, _ in points:
                    try:
                        row.append(smooth._DEEDS[deed](sum(
                            float(k) * at[x] for x, k in angle.items())) ** n)
                    except _WRONG:
                        break
                if len(row) == len(points) and all(map(math.isfinite, row)):
                    name = f"{called[deed]}{'^2' if abs(n) == 2 else ''}" + (
                        said if said[0] == "(" else f" {said}")
                    single.append((row, name, n > 0))
    single.sort(key=lambda one: not one[2])  # (rather «ctg x» than one over «tg x»)
    wanted = [much for _, much in points]
    for made in itertools.chain(((s,) for s in single), itertools.combinations(single, 2)):
        row = [math.prod(v) for v in zip(*(one[0] for one in made), strict=True)]
        if any(abs(v) < 1e-9 for v in row):
            continue
        by = [w / v for w, v in zip(wanted, row, strict=True)]
        if not all(_same(by[0], b) for b in by):
            continue
        much = Fraction(by[0]).limit_denominator(16)
        if abs(float(much) - by[0]) > 1e-7 or not much:
            continue
        up = [name for _, name, above in made if above]
        down = [name for _, name, above in made if not above]
        up = ([str(abs(much.numerator))] if abs(much.numerator) != 1 or not up else []) + up
        down = ([str(much.denominator)] if much.denominator != 1 else []) + down
        said = " * ".join(up)
        if down:
            said += "/" + (down[0] if len(down) == 1 else f"({' * '.join(down)})")
        return ("-" if much < 0 else "") + said
    return None


# --- what is asked --------------------------------------------------------------------------------


_GREEK = {"α": "p", "β": "q", "γ": "r", "φ": "s", "θ": "t", "δ": "u"}
SHORTEST, PRODUCT = "the shortest", "a product"


def _heard(text: str) -> tuple[str, Told, dict[str, str]] | None:
    """The words around a formula, and the formula."""
    words, pieces = holds._apart(text)
    made = [p for p in pieces if re.search(r"[-+*/:^()√]", p)]
    if len(pieces) != 1 or len(made) != 1 or re.search(r"[=<>≤≥?;]", made[0]):
        return None
    known, of = smooth.names(), made[0]
    free = [x for x in "pqrstuvwzhjg" if x not in of]
    spelled = {g: free.pop(0) for g in _GREEK if g in of}
    for greek, letter in spelled.items():
        of = of.replace(greek, f" {letter} ")
    def by_itself(met):
        """«ab» is a times b, «tgx» the deed upon x."""
        name = next((n for n in sorted(known, key=len, reverse=True) if met[0].startswith(n)), "")
        rest = "*".join(met[0][len(name):])
        return f"{name} {rest}" if name else rest

    of = re.sub(r"(?<![^\W\d_])[a-zх]{2,}(?![^\W\d_])", by_itself, of)
    of = re.sub(r"(?<=[^\W\d_])\s*-\s*(?=[^\W\d_])", " - ", of)
    alone = r"(?<![^\W\d_])[a-zх]"
    of = re.sub(rf"({alone})\s+(?=(?:[a-zх])(?![^\W\d_]))", r"\1*", of)
    of = re.sub(r"\s*:\s*", " / ", of)
    of = re.sub(r"(?<=[\w)])(\s*)(?=√)", "*", of)
    of = smooth.bracketed(holds._spelled(of), known)
    name = "|".join(sorted(map(re.escape, known), key=len, reverse=True)) or "$^"
    of = re.sub(rf"(?<=[\d)])\s*(?=\(|[a-zх]|(?:{name})\b)|(?<=(?<![^\W\d_])[a-zх])\s*(?=\()",
                "*", of)
    line = [shares.replace(t, key=t.text.casefold()) if t.text in known else t
            for t in shares.tokens(of)]
    letters = tuple(sorted({t.text for t in line if shares._is_letter(t)}))
    if not letters and "√" not in of or len(letters) > 5:
        return None
    node = smooth._signs(tuple(sorted(known))).tree(line)
    deeds = {(n.casefold(),): d for n, d in known.items()}
    return words, Told(node, deeds, letters), {v: k for k, v in spelled.items()}


def _made(told: Told, how: str, back: Mapping[str, str]) -> str | None:
    points = told.points()
    if len(points) < 8:
        return None

    def named(said: str) -> str:
        return re.sub(r"(?<![^\W\d_])[a-z](?![^\W\d_])", lambda m: back.get(m[0], m[0]), said)

    reader = _Reader(told.deeds)
    for _ in range(4):
        try:
            over = reader.of(told.node)
            break
        except _Finer:
            continue
    else:
        return None
    if (alone := over.number()) is not None:
        said = shares.told(alone)
        return said if how == SHORTEST and all(_same(float(alone), v) for _, v in points) else None
    if any(a[0] in {"sin", "cos"} for p in (over.top, over.under) for m in p for a, _ in m):
        said = _short_with_sines(told, points, smooth.names()) if how == SHORTEST else None
        return said and named(said)
    fit = []
    for said, product in _ways(over):
        if how == PRODUCT and not product:
            continue
        again = _heard(said)
        if again is None:
            node = None if re.search(r"[-+*/^()√ ]", said) else said
            right = node is not None and all(_same(at.get(_alone(said)[1], math.nan) * _alone(
                said)[0], v) for at, v in points)
        else:
            try:
                right = all(_same(_worth(again[1].node, again[1].deeds, {
                    **at}), v) for at, v in points)
            except (NotKnown, *_WRONG, KeyError):
                right = False
        if right:
            fit.append(said)
    if not fit:
        return None
    return named(min(fit, key=lambda s: (len(re.sub(r"\s", "", s)), s.count("-"))))


def _alone(said: str) -> tuple[float, str]:
    met = re.fullmatch(r"(-?\d*)([a-zх])", said)
    return (1.0, "") if met is None else (
        float(met[1] + ("1" if met[1] in {"", "-"} else "")), met[2])


def lesson_path() -> Path:
    return shares._LESSONS / "shorter.txt"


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
        asked, _, answer = line.rpartition(" | ")
        if line[:1] == "#" or not asked or (heard := _heard(asked)) is None:
            continue
        words = holds._lemmas(heard[0])
        fits[words] = fits.get(words, {SHORTEST, PRODUCT}) & {
            how for how in (SHORTEST, PRODUCT) if _made(*heard[1:2], how, heard[2]) == answer}
    return {words: next(iter(names)) for words, names in fits.items() if len(names) == 1}


def answered(text: str) -> str | None:
    try:
        if (heard := _heard(text)) is None:
            return None
        how = lesson().get(holds._lemmas(heard[0]))
        return how and _made(heard[1], how, heard[2])
    except (NotKnown, ArithmeticError, *_WRONG):
        return None


__all__ = ["PRODUCT", "SHORTEST", "answered", "lesson"]
