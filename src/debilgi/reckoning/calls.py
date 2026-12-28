"""«f(x) = 2 * x + 1. Чему равно f(3)?»: a name with brackets after it, and what it stands for.

What the brackets do is not told here. It is the one of ``READINGS`` that comes out right in every
line of a lesson (``calls.txt``), as with signs (``signs``): what stands in the brackets may take
the places of the letters in the order they were named, or from the end, or be so many times the
name. Where the lines do not settle it, nothing is read. A call put in full is a line of signs as
any other, and is worked out, or turned round, by what is there for those.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning.asked import lesson_path

_NAME = re.compile(r"(?<![\w)])([^\W\d]\w*)\(")  # (right by it: «в (3 + 2)» is no call)
_WORD = re.compile(r"[^\W\d⁰¹²³⁴-⁹]+")  # (not «x²»: that is a sign done with x)
_OF_IT = re.compile(r"[^.,;?!\n\d]*$")  # what leads up to it («Функция», «если»)
_DEEP = 40  # one told by itself has no end
_LONG = 4000


class NoEnd(Exception):
    """A call that can not be put in full."""


@dataclass(frozen=True)
class Told:
    places: tuple[str, ...]
    how: str


def _in_order(told: Told, given: Sequence[str]) -> str | None:
    if len(told.places) != len(given):
        return None
    put = dict(zip(told.places, given, strict=True))
    return _WORD.sub(lambda w: f"({put[w[0]]})" if w[0] in put else w[0], told.how)


def _from_the_end(told: Told, given: Sequence[str]) -> str | None:
    return _in_order(told, tuple(reversed(given)))


def _so_many_times(told: Told, given: Sequence[str]) -> str | None:
    return f"({told.how}) * ({given[0]})" if len(given) == 1 else None


Reading = Callable[[Told, Sequence[str]], str | None]
READINGS: tuple[Reading, ...] = (_in_order, _from_the_end, _so_many_times)


def _bracket(text: str, at: int, places: int = 0) -> tuple[list[str], int] | None:
    """What stands between the bracket at ``at`` and its pair, by commas of its own, and where
    it ends. «f(1,5)» is one number where one is waited for, and two where two are (``places``)."""
    depth, parts, start = 0, [], at + 1
    for i in range(at, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        inside = text[i] == "," and text[i - 1].isdecimal() and text[i + 1:i + 2].isdecimal()
        if text[i] in ",;" and depth == 1 and not (inside and places == 1) or not depth:
            parts.append(text[start:i].strip())
            start = i + 1
        if not depth:
            return (parts, i + 1) if all(parts) else None
    return None


def told_in(text: str) -> tuple[dict[str, Told], str]:
    """What the text says the names with brackets to be, and the text without those lines."""
    found: dict[str, Told] = {}
    rest, at = [], 0
    for name in _NAME.finditer(text):
        if name.start() < at or (inside := _bracket(text, name.end() - 1)) is None:
            continue
        places, end = inside
        says = re.match(r"\s*=\s*((?:\([^()\n]*\)|.)+?)\s*(?=[;?!\n]|[.,](?!\d)|$|"
                        r"(?<=[\w)])\s+[^\W\d_]{2,}(?![\w(]))", text[end:])  # (a word goes on)
        # (a call with a number in it asks, or tells of one case)
        if says is None or len(set(places)) < len(places) or not all(
                _WORD.fullmatch(p) for p in places) or "?" in says[1] or not set(
                _WORD.findall(says[1])) & set(places):
            continue
        found[name[1]] = Told(tuple(places), says[1])
        stop = end + says.end()
        rest.append(_OF_IT.sub("", text[at:name.start()]))
        at = stop + (text[stop:stop + 1] in {".", ",", ";"})
    return found, "".join([*rest, text[at:]])


def in_full(text: str, told: dict[str, Told], reading: Reading, deep: int = 0) -> str:
    """The text with every call of what was told put in full."""
    if deep > _DEEP or len(text) > _LONG:
        raise NoEnd(text[:80])
    out, at = [], 0
    for name in _NAME.finditer(text):
        if name.start() < at or name[1] not in told or (
                inside := _bracket(text, name.end() - 1, len(told[name[1]].places))) is None:
            continue
        given = [in_full(g, told, reading, deep + 1) for g in inside[0]]
        if (put := reading(told[name[1]], given)) is None:
            raise NoEnd(name[0])
        out += [text[at:name.start()], f"({in_full(put, told, reading, deep + 1)})"]
        at = inside[1]
    return "".join([*out, text[at:]])


def learnt_from(lines: Iterable[str], worth: Callable[[str], str | None]) -> Reading | None:
    """The one reading with which every line comes out: «f(a, b) = a - b; f(7, 2) = 5»."""
    lines = [line.rpartition(";") for line in lines]

    def holds(reading: Reading) -> bool:
        for telling, _, case in lines:
            told, _ = told_in(telling)
            asked, _, comes = case.rpartition("=")
            try:
                found = worth(in_full(asked.strip(), told, reading)) if told else None
            except NoEnd:
                return False
            if found is None or found != comes.strip():
                return False
        return True

    fit = [r for r in READINGS if holds(r)] if lines else []
    return fit[0] if len(fit) == 1 else None


def _worth(line: str) -> str | None:
    from debilgi.reckoning.signs import NotKnown
    from debilgi.reckoning.written import signs

    try:
        found = known.reckon(line) if (known := signs()) else None
    except NotKnown:
        return None
    return None if found is None else str(found)


def reading() -> Reading | None:
    path = lesson_path().with_name("calls.txt")
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Reading | None:
    return learnt_from([line for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.startswith("#")], _worth)


@dataclass(frozen=True)
class Put:
    """A turn with its calls in full, and what was asked by a call alone («f(3)»)."""

    text: str
    asked: str = ""
    from_before: bool = False  # something in it was told before this turn

    def back(self, said: str) -> str:
        """The answer told of what was asked: «f(3) = 7», not of what it was worked out by."""
        if not self.asked or "=" not in said:
            return said
        return f"{self.asked} = {said.rpartition('=')[2].strip()}"


def put_in_full(text: str, before: Iterable[str] = ()) -> Put | None:
    """``None``: there is no call in it of what was told, here or before."""
    if not _NAME.search(text) or (how := reading()) is None:
        return None
    told: dict[str, Told] = {}
    for line in before:
        told |= told_in(line)[0]
    own, rest = told_in(text)
    told |= own
    calls: list = []  # (those that stand in no other)
    for name in _NAME.finditer(rest):
        if name[1] in told and (not calls or name.start() >= calls[-1][1][1]) and (
                inside := _bracket(rest, name.end() - 1, len(told[name[1]].places))):
            calls.append((name, inside))
    if not calls:
        return None
    try:
        full = in_full(rest, told, how)
        first, inside = calls[0]
        call = rest[first.start():inside[1]]
        alone = "=" not in re.sub(r"=\s*\?", "", rest) and not re.search(
            r"[-+*/^]\s*$", rest[:first.start()]) and not re.match(
            r"\s*[-+*/^]", rest[inside[1]:])
        return Put(full, call if len(calls) == 1 and alone else "", bool(told.keys() - own))
    except NoEnd:
        return None
