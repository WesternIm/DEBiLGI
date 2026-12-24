"""What a word does to the numbers beside it, found from lists alone.

A list is words and numbers: a bill, a table, a clay tablet in a language nobody reads. If the
number beside some word keeps coming out of the numbers before it, the word says so: it stands by
their sum, by how many there were, by what is left of the first. Which word that is, and which of
these it does, is not told here: every word that comes back is tried with every way. In talk
(``DEBILGI_THOUGHT_NUMBERS``) the lists are the lines one wrote.

A number may be near a sum by chance, and small ones often are. So each closeness is weighed by how
often any other number of these lists would have come as near, and what is left after trying so many
words is held to be found. What was found on some lists can be asked of others (``tried``). Numbers
that are lost or not sure are counted apart and never as a miss.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import exp, log

_SURE = 0.01  # so seldom may a word be found by chance, all tries counted


@dataclass(frozen=True)
class Entry:
    """A number and the words told before it. ``sure``: neither broken nor about so many."""

    words: tuple[str, ...]
    number: Fraction
    sure: bool = True


@dataclass(frozen=True)
class Case:
    """A number beside the word, and what the way makes of the numbers before it."""

    number: Fraction
    made: Fraction
    chance: float  # how often any number of the lists is as near as this one
    of: tuple[Fraction, ...] = ()

    @property
    def right(self) -> bool:
        return self.number == self.made


@dataclass(frozen=True)
class Finding:
    word: str
    way: str
    cases: tuple[Case, ...]
    lost: int = 0          # lists too broken to tell
    by_chance: float = 1.0

    @property
    def right(self) -> int:
        return sum(c.right for c in self.cases)


def _first_less_rest(numbers: Sequence[Fraction]) -> Fraction:
    return numbers[0] - sum(numbers[1:], Fraction(0))


WAYS: dict[str, Callable[[Sequence[Fraction]], Fraction]] = {
    "sum": lambda numbers: sum(numbers, Fraction(0)),
    "count": lambda numbers: Fraction(len(numbers)),
    "largest": max,
    "left": _first_less_rest,
}


# --- reading a list ---------------------------------------------------------------------------

_PARTS = {"½": Fraction(1, 2), "¼": Fraction(1, 4), "¾": Fraction(3, 4), "⅓": Fraction(1, 3),
          "⅔": Fraction(2, 3), "⅛": Fraction(1, 8), "⅜": Fraction(3, 8), "⅕": Fraction(1, 5)}
_TOKEN = re.compile(
    r"(?P<number>\d+(?:[.,]\d+)?(?:\s?[½¼¾⅓⅔⅛⅜⅕])?|[½¼¾⅓⅔⅛⅜⅕])(?![\w-])|(?P<lost>…|\.\.\.|\[[^\]]*\]|\?)"
    r"|(?P<about>[≈~])|(?P<word>[^\W\d_][\w*₀-₉'-]*|\*\d[\w*₀-₉'-]*)")


def read_list(text: str) -> tuple[Entry, ...]:
    """«Хлеб 50, молоко 80» → what is told beside each number. Lost: «…», «[ ]», «?»."""
    found, words, sure = [], [], True
    for token in _TOKEN.finditer(text):
        kind = token.lastgroup
        if kind == "word":
            if words and not sure:  # («лук …, соль 5»: there was a number, and it is gone)
                found.append(Entry(tuple(words), Fraction(0), False))
                words, sure = [], True
            words.append(token["word"].casefold())
        elif kind == "number":
            found.append(Entry(tuple(words), _number(token["number"]), sure))
            words, sure = [], True
        elif kind == "lost" and found and not words:  # («130 …»: more of it may be gone)
            found[-1] = replace(found[-1], sure=False)
            sure = False
        else:
            sure = False
    return tuple(found)


def _number(said: str) -> Fraction:
    part = _PARTS.get(said[-1])
    whole = (said[:-1] if part is not None else said).strip().replace(",", ".")
    return (Fraction(whole) if whole else Fraction(0)) + (part or 0)


# --- finding ----------------------------------------------------------------------------------


def find(lists: Iterable[Sequence[Entry]], among: set[str] | None = None
         ) -> tuple[Finding, ...]:
    """The words (only those ``among`` some, if given) whose number comes out of those before it,
    surest first."""
    lists = [tuple(entries) for entries in lists]
    numbers = [e.number for entries in lists for e in entries if e.sure]
    met: dict[str, int] = {}
    for entries in lists:
        for word in {w for e in entries for w in e.words}:
            met[word] = met.get(word, 0) + 1
    again = [word for word, times in met.items() if times > 1]
    # (a word asked about is no surer for that: all that might have been found are counted)
    tries = len(again) * len(WAYS)
    found = [t for word in again if among is None or word in among for way in WAYS
             if (t := tried(lists, word, way, numbers)).right > 1 and t.by_chance * tries < _SURE]
    best: dict[str, Finding] = {}
    for one in sorted(found, key=lambda f: f.by_chance):
        best.setdefault(one.word, one)
    return tuple(best.values())


def tried(lists: Iterable[Sequence[Entry]], word: str, way: str,
          numbers: Sequence[Fraction] | None = None) -> Finding:
    """How a way does for a word on these lists, whether or not it was found on them."""
    lists = [tuple(entries) for entries in lists]
    numbers = numbers or [e.number for entries in lists for e in entries if e.sure]
    cases, lost = [], 0
    for entries in lists:
        since = 0
        for at, entry in enumerate(entries):
            if word not in entry.words:
                continue
            # («all» at the end may be of the whole list, or of what came since the last «all»)
            runs = [r for start in sorted({0, since}) if len(r := entries[start:at]) > 1]
            since = at + 1
            if not runs:
                continue
            whole = [r for r in runs if all(e.sure for e in r)]
            if not entry.sure or not whole:
                lost += 1
                continue
            cases.append(_case(entry.number, [[e.number for e in r] for r in whole],
                               WAYS[way], numbers))
    return Finding(word, way, tuple(cases), lost, _together([c.chance for c in cases]))


def _case(number: Fraction, runs: Sequence[Sequence[Fraction]], way,
          numbers: Sequence[Fraction]) -> Case:
    made = [way(run) for run in runs]

    def off(value: Fraction, by: Fraction) -> Fraction:
        return abs(value - by) / max(abs(value), abs(by), Fraction(1))

    near = min(off(number, m) for m in made)
    others = len(numbers) - 1  # (this very number is one of them)
    as_near = max(0, sum(min(off(other, m) for m in made) <= near for other in numbers) - 1)
    # with few numbers seen that says little, so one more stands for any that might have been:
    # as many are met between 1 and 10 as between 10 and 100, and no number is finer than 1
    top = max(10.0, *(float(n) for n in numbers))
    might = min(1.0, sum((2 * float(near) + 1 / max(1.0, float(abs(m)))) / log(top) for m in made))
    best = min(range(len(made)), key=lambda i: off(number, made[i]))
    return Case(number, made[best], min(1.0, (as_near + might) / (others + 1)), tuple(runs[best]))


def _together(chances: Sequence[float]) -> float:
    """How seldom so many so small chances come together where nothing is behind them."""
    if not chances:
        return 1.0
    x = -sum(log(c) for c in chances)
    term, total = 1.0, 1.0
    for i in range(1, len(chances)):
        term *= x / i
        total += term
    return min(1.0, exp(-x) * total)


# --- in talk ----------------------------------------------------------------------------------

_ASKED_FOR = re.compile(
    r"(?P<told>.*\d.*?)(?P<word>[^\W\d_][\w'-]*)\s*[:=—–-]?\s*\?+\s*", re.DOTALL)
_WHAT = re.compile(r"\s*что\b(?P<rest>[^?]*)\?+\s*", re.IGNORECASE)
_SAID = {"sum": "сумма чисел перед ним", "count": "сколько чисел перед ним",
         "largest": "самое большое число перед ним", "left": "что осталось от первого числа"}


def answered(text: str, lines: Iterable[str], hedge: str = "наверное") -> str | None:
    """«Хлеб 30, сыр 40, итого?» → «70», and «Что значит «итого»?»: by the lists of these lines,
    if they show what the word stands by. It is only found, so said as a guess."""
    if "?" not in text:
        return None
    asked, told = _ASKED_FOR.fullmatch(text), _WHAT.fullmatch(text)
    if asked is None and told is None:
        return None
    lists = [e for line in lines if line != text and "?" not in line
             and len(e := read_list(line)) > 1]
    words = {asked["word"].casefold()} if asked is not None else {
        w.casefold() for w in re.findall(r"[^\W\d_][\w'-]*", told["rest"])}
    if asked is None and len(words) > 2:  # («что такое X», «что значит X»: of the word itself)
        return None
    found = next(iter(find(lists, words)), None)
    if found is None:
        return None
    if asked is not None:
        entries = read_list(asked["told"])
        if len(entries) < 2 or not all(e.sure for e in entries):
            return None
        run = tuple(e.number for e in entries)
        return f"{hedge.capitalize()}, {_reckoned(found.way, run, WAYS[found.way](run))}."
    return f"{hedge.capitalize()}, {_stands_by(found)}"


def why(lines: Sequence[str]) -> str | None:
    """Why the last list was closed with that number: what the word stood by in those before."""
    if not lines or (asked := _ASKED_FOR.fullmatch(lines[-1])) is None or (
            answered(lines[-1], lines[:-1]) is None):
        return None
    lists = [e for line in lines[:-1] if "?" not in line and len(e := read_list(line)) > 1]
    said = _stands_by(find(lists, {asked["word"].casefold()})[0])
    return f"{said[:1].upper()}{said[1:]}"


def _stands_by(found: Finding) -> str:
    shown = next(c for c in reversed(found.cases) if c.right)
    return (f"у слова «{found.word}» стоит {_SAID[found.way]}: "
            f"{_reckoned(found.way, shown.of, shown.made)}. "
            f"Сошлось {found.right} из {len(found.cases)}.")


def _reckoned(way: str, run: Sequence[Fraction], made: Fraction) -> str:
    if way in {"sum", "left"}:
        return (" + " if way == "sum" else " - ").join(map(_written, run)) + f" = {_written(made)}"
    return _written(made)


def _written(number: Fraction) -> str:
    if number.denominator == 1:
        return str(number.numerator)
    shown = f"{float(number):.6f}".rstrip("0").replace(".", ",")
    return shown if Fraction(shown.replace(",", ".")) == number else str(number)
