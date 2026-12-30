"""«def f(x): return x * 2 + 1. Что вернёт f(7)?»: code is thought through as a formula is.

What a sign of a language does was found by small sums that were run in it («9 % 2» gave 1), the
same way signs of maths are learnt from true lines (``shares``); what a word does («return»,
«while»), by which deed made real functions come out as they do when run
(``scripts/offline/learnt/coded.py``, ``books/coded.json``). Here nothing is run: the function is
read into its steps, and each step is reckoned.

One text may be of several languages, and «7 / 2» is not the same in all: each that can read it
is asked, and where they do not agree, that is what is told.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import ClassVar

from debilgi.language import by_places as places
from debilgi.reckoning import shares
from debilgi.reckoning.heaps import Way

DEEDS = ("give", "choose", "otherwise", "repeat", "count")
_BETWEEN = "between"
_MOST = 2000  # steps of one count: a loop with no end is left
_DEEP = 40
_CUT = re.compile(r"[^\W\d]\w*|\d+(?:\.\d+)?|[(){}\[\],;]|\n|[^\w\s(){}\[\],;]+")
# (what is written for people; «n // 2» is a sign there)
_NOTES = re.compile(r'""".*?"""|/\*.*?\*/|(?<![\w)] )(?<![\w)])//[^\n]*'
                    r"|(?m:^\s*#[^\n]*| #\s[^\n]*)", re.S)
# (a sentence of the talk ends there: in code nothing follows a full stop and a gap)
_TALK = re.compile(r"(?<=[\w)\]])[.?!]\s+(?=[^\W\d])")
_ALIKE = frozenset({"==", "!=", ">=", "<=", "===", "!=="})
_ASKED = re.compile(r"(?<![\w.])([^\W\d]\w*)\(([^()]*)\)")


def _yes(told: Callable) -> Way:
    def do(a, b):
        return Fraction(bool(told(a, b)))

    return Way(do, "more", None, do)


class Signs(shares.Signs):
    """Signs of code may also ask whether something holds: 1 where it does, 0 where not."""

    more: ClassVar[tuple[Way, ...]] = (*shares.MORE_WAYS, *map(_yes, (
        operator.gt, operator.lt, operator.ge, operator.le, operator.eq, operator.ne)))


# of two things that hold or not: whether they do, or, as some languages have it, one of the two
BOTH = tuple(Way(do, "more", None, do) for do in (
    lambda a, b: Fraction(bool(a and b)), lambda a, b: Fraction(bool(a or b)),
    lambda a, b: b if a else a, lambda a, b: a if a else b))
WAYS = (*shares.SIGN_WAYS, *Signs.more, *BOTH)


class Left(Exception):
    """Something here is not known, so nothing is said."""


@dataclass
class Language:
    signs: Signs
    asks: Mapping[tuple[str, str], tuple[int, int, int]]  # «a ? b : c» → what is asked, yes, no
    worth: Mapping[str, Fraction]  # words that are a number («true»)
    parts: bool = True  # «7.0 / 2» is done as «7 / 2» is
    most: int | None = None  # a greater number does not fit in it
    seen: dict = field(default_factory=dict)


def spelled(piece: str) -> str:
    """A sign of several strokes, or a word used as one, as one sign that maths has not taken."""
    if len(piece) == 1:
        return piece
    return chr(0xE000 + sum(ord(c) * 131 ** i for i, c in enumerate(piece)) % 6000)


def is_sign(piece: str) -> bool:
    return not (piece[0].isalnum() or piece[0] in "(){}[],;\n_") or piece in {"and", "or"}


def pieces(text: str) -> list[str]:
    """The pieces of code. A block told by its indent is put in brackets as the others are."""
    text = _NOTES.sub("", text.replace("\r", ""))
    if "{" in text:
        return _CUT.findall(text)
    text = _TALK.sub("\n", text)
    out: list[str] = []
    deep: list[int] = []
    for line in text.expandtabs(4).split("\n"):
        if not line.strip():
            continue
        at = len(line) - len(line.lstrip())
        if deep and at > deep[-1]:
            while out and out[-1] in {":", "\n"}:
                out.pop()
            out.append("{")
        elif deep:
            while len(deep) > 1 and at < deep[-1]:
                out.append("}")
                deep.pop()
        if not deep or at > deep[-1]:
            deep.append(at)
        out += [*_on_one_line(_CUT.findall(line)), "\n"]
    return out + ["}"] * (len(deep) - 1)


def _on_one_line(line: list[str]) -> list[str]:
    """«def f(x): return x + 1»: what goes on after the colon is the block of it."""
    deep = 0
    for i, piece in enumerate(line):
        deep += (piece in "([") - (piece in ")]")
        if piece == ":" and not deep and "?" not in line[:i] and i + 1 < len(line):
            return [*line[:i], "{", *_on_one_line(line[i + 1:]), "}"]
    return line


def _shut(line: list[str], at: int) -> int:
    deep = 0
    for i in range(at, len(line)):
        deep += (line[i] in "({[") - (line[i] in ")}]")
        if not deep:
            return i
    raise Left


def _by(line: list[str], mark: str) -> list[list[str]]:
    """Parts between marks that stand in no brackets of their own."""
    parts, deep = [[]], 0
    for piece in line:
        deep += (piece == "(") - (piece == ")")
        if piece == mark and not deep:
            parts.append([])
        else:
            parts[-1].append(piece)
    return parts


@dataclass(frozen=True)
class Function:
    name: str
    given: tuple[str, ...]
    body: tuple[str, ...]
    names: frozenset[str]


def functions(text: str) -> list[Function]:
    """A name, brackets with other names, and a block: whatever words stand around them."""
    line, found, at = pieces(text), [], 0
    while at < len(line):
        if line[at] != "(" or not at or not re.match(r"[^\W\d]", line[at - 1]):
            at += 1
            continue
        try:
            end = _shut(line, at)
            start = next(i for i in range(end + 1, len(line)) if line[i] in "{;")
            stop = _shut(line, start) if line[start] == "{" else None
        except (Left, StopIteration):
            break
        if stop is None:
            at += 1
            continue
        body = line[start:stop + 1]
        # (of «int a» and «a int» it is the one that the block speaks of)
        given = tuple(next((p for p in reversed(part) if p in body), part[-1] if part else "")
                      for part in _by(line[at + 1:end], ","))
        if line[at - 1] not in _heads() and all(re.match(r"[^\W\d]", g) for g in given):
            put = {a for a, b in zip(body, body[1:], strict=False) if re.match(r"[^\W\d]", a) and (
                b in {"++", "--"} or b[-1] == "=" and b not in _ALIKE)}
            found.append(Function(line[at - 1], given, tuple(body),
                                  frozenset({*given, *put, line[at - 1]})))
            at = stop
        at += 1
    return found


def _heads() -> frozenset[str]:
    return frozenset(book()[1]) if _BOOK.exists() else frozenset()


# --- the steps -----------------------------------------------------------------------------------


def steps(line: list[str], deeds: Mapping[str, str], names: frozenset[str]) -> list[tuple]:
    out, at = [], 0
    while at < len(line):
        step, to = _step(line, at, deeds, names)
        at = max(to, at + 1)
        if step:
            out.append(step)
    return out


def _step(line, at, deeds, names):
    while at < len(line) and line[at] in {"\n", ";"}:
        at += 1
    if at >= len(line):
        return None, at
    if line[at] == "{":
        end = _shut(line, at)
        return ("all", steps(line[at + 1:end], deeds, names)), end + 1
    word = line[at]
    free = bool(re.match(r"[^\W\d]", word)) and word not in names
    deed = deeds.get(word) if free else None
    if deed is None and free:  # («int x = 1», «let x = 1»: it does nothing by itself)
        return _step(line, at + 1, deeds, names) if (
            at + 1 < len(line) and line[at + 1] not in {"\n", ";", "}"}) else (None, at + 1)
    if deed in {"choose", "repeat", "count"}:
        return _asking(line, at, deed, deeds, names)
    if deed == "otherwise":
        raise Left
    start = end = at + (deed == "give")
    deep = 0
    while end < len(line) and (deep or line[end] not in {"\n", ";", "}"}):
        deep += (line[end] == "(") - (line[end] == ")")
        end += 1
    told = line[start:end]
    if deed == "give":
        return ("give", told), end
    if len(told) == 2 and (one := {"++", "--"} & set(told)):
        name = next(p for p in told if p not in one)
        return ("put", name, [name, one.pop()[0], "1"]), end
    if len(told) > 2 and told[1][-1] == "=" and told[1] not in _ALIKE:
        by = told[1].rstrip("=").rstrip(":")
        return ("put", told[0], [told[0], by, "(", *told[2:], ")"] if by else told[2:]), end
    if told:
        raise Left  # (something is done here that is not seen)
    return None, end


def _asking(line, at, deed, deeds, names):
    """«if (…) … else …», «while …: …», «for (…; …; …) …»."""
    to = at + 1
    if to < len(line) and line[to] == "(" and (end := _shut(line, to)) + 1 < len(line) and not (
            is_sign(line[end + 1])):
        asked, to = line[to + 1:end], end + 1
    else:
        while to < len(line) and line[to] != "{":
            to += 1
        asked = line[at + 1:to]
    block, to = _step(line, to, deeds, names)
    if deed == "count":
        parts = _by(asked, ";")
        if len(parts) != 3:
            raise Left
        return ("all", [*steps(parts[0], deeds, names), ("repeat", parts[1], ("all", [
            *([block] if block else []), *steps(parts[2], deeds, names)]))]), to
    if deed == "repeat":
        return ("repeat", asked, block), to
    after = to
    while after < len(line) and line[after] in {"\n", ";"}:
        after += 1
    other = None
    if after < len(line) and line[after] not in names:
        if (then := deeds.get(line[after])) == "otherwise":
            other, to = _step(line, after + 1, deeds, names)
        elif then == "choose" and line[after] != line[at]:  # («elif»: the same, where it was not)
            other, to = _step(line, after, deeds, names)
    return ("choose", asked, block, other), to


# --- the count -----------------------------------------------------------------------------------


class _Given(Exception):
    def __init__(self, value: Fraction) -> None:
        super().__init__()
        self.value = value


def result(function: Function, given, language: Language, deeds: Mapping[str, str],
           deep: int = 0) -> Fraction | None:
    """What the function gives for these numbers, or ``None`` where something was not known."""
    if len(given) != len(function.given) or deep > _DEEP:
        return None
    try:
        plan = steps(list(function.body), deeds, function.names)
        _Count(function, language, deeds, deep).all_of(
            plan, dict(zip(function.given, map(Fraction, given), strict=True)))
    except _Given as told:
        return told.value
    except (Left, shares.NotKnown, KeyError, IndexError, RecursionError):
        return None
    return None


class _Count:
    def __init__(self, function, language, deeds, deep) -> None:
        self.of, self.language, self.deeds, self.deep = function, language, deeds, deep
        self.done = 0

    def all_of(self, plan, held) -> None:
        for deed, *rest in plan:
            self.done += 1
            if self.done > _MOST:
                raise Left
            if deed == "all":
                self.all_of(rest[0], held)
            elif deed == "give":
                raise _Given(self.worth(rest[0], held))
            elif deed == "put":
                held[rest[0]] = self.worth(rest[1], held)
            elif deed == "choose":
                if step := rest[1] if self.worth(rest[0], held) else rest[2]:
                    self.all_of([step], held)
            else:
                while self.worth(rest[0], held):
                    self.done += 1
                    if self.done > _MOST:
                        raise Left
                    if rest[1]:
                        self.all_of([rest[1]], held)

    def worth(self, line, held) -> Fraction:
        line = list(line)
        while line and line[0] == "(" and _shut(line, 0) == len(line) - 1:
            line = line[1:-1]
        if asked := self._chosen(line, held):
            return self.worth(asked, held)
        out, at = [], 0
        while at < len(line):
            piece = line[at]
            if piece == "(" or piece == self.of.name and line[at + 1:at + 2] == ["("]:
                called = piece != "("
                end = _shut(line, at + called)
                inner = line[at + called + 1:end]
                value = self.worth(inner, held) if not called else result(
                    self.of, [self.worth(part, held) for part in _by(inner, ",")],
                    self.language, self.deeds, self.deep + 1)
                if value is None:
                    raise Left
                out.append(value)
                at = end
            elif piece in held:
                out.append(held[piece])
            elif is_sign(piece):
                out.append(spelled(piece))
            elif piece[0].isdigit():
                if "." in piece and not self.language.parts:
                    raise Left  # (how a sign goes hangs there on how a number is written)
                out.append(Fraction(piece))
            elif piece in self.language.worth:
                out.append(self.language.worth[piece])
            else:
                raise Left
            at += 1
        if not self.language.parts and any(
                isinstance(v, Fraction) and v.denominator != 1 for v in out):
            raise Left
        return self._reckoned(tuple(out))

    def _chosen(self, line, held):
        """«a ? b : c», «b if a else c»: which of the three it comes to."""
        deep, at = 0, []
        for i, piece in enumerate(line):
            deep += (piece == "(") - (piece == ")")
            if not deep and piece not in held and any(piece in p for p in self.language.asks):
                at.append(i)
        if len(at) != 2 or (how := self.language.asks.get((line[at[0]], line[at[1]]))) is None:
            return None
        parts = line[:at[0]], line[at[0] + 1:at[1]], line[at[1] + 1:]
        return parts[how[1] if self.worth(parts[how[0]], held) else how[2]]

    def _reckoned(self, line) -> Fraction:
        known = self.language
        if line not in known.seen:
            tokens = [shares.Token("num", str(p), str(p), 0, 0, p) if isinstance(p, Fraction)
                      else shares.Token("sign", p, p, 0, 0) for p in line]
            known.seen[line] = known.signs.worth(known.signs.tree(tokens), {})
        value = known.seen[line]
        if value is None or known.most is not None and abs(value) > known.most:
            raise Left
        return value


# --- the book -------------------------------------------------------------------------------------

_BOOK = places._BOOKS / "coded.json"


def kept(signs: Signs) -> dict:
    """Signs as they lie in the book: which way each goes, and which of two is done first."""
    return {"does": [["".join(key), place, WAYS.index(sign.way),
                      None if sign.other is None else str(sign.other), sign.on_left]
                     for (key, place), sign in signs.known.items() if sign.way in WAYS],
            "first": [["".join(a), "".join(b), goes] for (a, b), goes in signs.first.items()]}


def _taken(told: Mapping) -> Signs:
    signs = Signs()
    for key, place, way, other, on_left in told["does"]:
        signs.known[(key,), place] = shares.Sign(
            place, WAYS[way], None if other is None else Fraction(other), on_left)
        signs.left_of[(key,)] |= {"number", "made", "part"}
    signs.first = {((a,), (b,)): goes for a, b, goes in told["first"]}
    return signs


@lru_cache(maxsize=1)
def book() -> tuple[dict[str, Language], dict[str, str]]:
    told = json.loads(_BOOK.read_text("utf-8"))
    return {name: Language(
        _taken(one["signs"]), {(a, b): tuple(how) for a, b, how in one["asks"]},
        {w: Fraction(v) for w, v in one["worth"].items()}, one["parts"], one["most"])
        for name, one in told["languages"].items()}, told["deeds"]


def answered(text: str) -> str | None:
    """What a function told in the turn gives for the numbers it is asked with."""
    if not _BOOK.exists() or "(" not in text:
        return None
    languages, deeds = book()
    told = {f.name: f for f in functions(text)}
    asked = next((c for c in reversed(list(_ASKED.finditer(text))) if c[1] in told and re.fullmatch(
        r"\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*\s*", c[2])), None)
    if asked is None:
        return None
    given = [Fraction(n.strip()) for n in asked[2].split(",")]
    named = [n for n in languages if re.search(rf"(?i)(?<!\w){re.escape(n)}(?!\w)", text)]
    comes: dict[Fraction, list[str]] = {}
    for name in named or languages:
        if (value := result(told[asked[1]], given, languages[name], deeds)) is not None:
            comes.setdefault(value, []).append(name)
    if not comes:
        return None
    if len(comes) == 1:
        return f"{asked[0]} = {shares.told(next(iter(comes)))}"
    return "; ".join(f"{asked[0]} = {shares.told(v)} ({', '.join(n)})" for v, n in comes.items())


__all__ = ["DEEDS", "Function", "Language", "Signs", "answered", "book", "functions", "is_sign",
           "kept", "pieces", "result", "spelled"]
