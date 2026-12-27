"""Small and large measures (``DEBILGI_THOUGHT_TIME``): «Сколько секунд в 3 минутах?», «Что
дольше, 3 минуты или 200 секунд?».

What is told is only how much of one there is in another («В минуте 60 секунд», «В ящике 5
коробок»), by the developers in a file or by people in talk. The measures stand on one another
like the steps of a ladder, and the agent goes along them, multiplying up and dividing down; no
table of times, lengths or weights is in the code, and made-up measures do as well. How people ask
for it, and which word asks for the larger one, is learnt from a lesson of requests with answers.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking

ENV_LESSON = "DEBILGI_MEASURES_LESSON"

_ROOT = Path(__file__).resolve().parents[3]
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]")
_ENDS = re.compile(r"(?:ами|ями|ой|ей|ом|ем|ов|ев|ам|ям|ах|ях|[аяыиуюеоь])$")
_NEW = "~"  # what a new word is made of, whatever its ending
_HOW_MANY = "сколько"
_STEPS = 12  # so many steps of a ladder at most
_BACK = 12  # so many lines before are looked at


@lru_cache(maxsize=16384)
def names(word: str) -> frozenset[str]:
    """What the thing may be called in a dictionary: a word nobody knows may be of several."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    low = word.casefold().replace("ё", "е")
    reads = DEFAULT_MORPHOLOGY.parse_word(low)
    found = {r.lemma.replace("ё", "е") for r in reads if r.part_of_speech == "noun"}
    # (the dictionary itself is asked: a form heard once in talk is still a new word)
    if not DEFAULT_MORPHOLOGY.knows(low) or all(
            r.part_of_speech == "interjection" for r in reads):
        found.add(_NEW + _ENDS.sub("", low))  # («зума», «зумой»: nobody knows how it is called)
    return frozenset(found)


@lru_cache(maxsize=16384)
def lemma(word: str) -> tuple[str, str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return (word.casefold(), "") if best is None else (
        best.lemma.replace("ё", "е"), best.part_of_speech or "")


def number(token: str) -> Fraction | None:
    from debilgi.reckoning.shares import _counted

    if not token:return None
    if token[0].isdigit():
        # Exact arithmetic tokens only. A digit-leading clock literal is
        # a coordinate, not a scalar Fraction or a crashing conversion.
        if len(token)>128 or not re.fullmatch(r"\d+(?:[.,]\d*)?(?:[eE][+-]?\d+)?|\d+/\d+",token):
            return None
        if "/" in token and int(token.split("/")[-1])==0:return None
        exponent=re.search(r"[eE]([+-]?\d+)$",token)
        if exponent and abs(int(exponent[1]))>1000:return None
        return Fraction(token.replace(",", "."))
    return _counted(token) if len(token) > 2 and token[0].isalpha() and lemma(
        token)[1] != "noun" else None


# --- the ladder ------------------------------------------------------------------------------


@dataclass
class Ladder:
    """Which measure holds how many of which."""

    holds: dict[str, dict[str, Fraction]] = field(default_factory=lambda: defaultdict(dict))
    # Direct coefficient conflicts are retained, never overwritten according
    # to message order. `holds` still exposes the first direct coefficient
    # for its historical in-memory shape; use rates/goes to prove conversion.
    disputed: dict[tuple[str, str], set[Fraction]] = field(default_factory=dict)

    def rates(self, large: str, small: str) -> tuple[Fraction, ...]:
        held = self.holds.get(large, {}).get(small)
        return () if held is None else tuple(sorted({held, *self.disputed.get((large, small), ())}))

    def told(self, line: str) -> bool:
        """«В минуте 60 секунд»: nothing more may stand in the line."""
        words = _TOKEN.findall(line.strip().rstrip("."))
        if len(words) == 5 and lemma(words[2])[0] == "быть":
            del words[2]  # («В минуте есть 60 секунд»)
        if len(words) != 4 or words[0].casefold() not in {"в", "во"} or (
                many := number(words[2])) is None or not many:
            return False
        large, small = names(words[1]), names(words[3])
        if not large or not small or large & small:
            return False
        for one in large:
            for other in small:
                earlier = self.holds[one].setdefault(other, many)
                if earlier != many:
                    self.disputed.setdefault((one, other), {earlier}).add(many)
        return True

    def known(self, word: str) -> bool:
        return any(n in self.holds or any(n in held for held in self.holds.values())
                   for n in names(word))

    def goes(self, start: str, goal: str) -> Fraction | None:
        """Unique exact conversion in a consistent reachable ratio component.

        Reaching a target by one path is not proof that every other path or
        a cycle agrees. Check the supplied connected component to closure
        within the existing depth/time bound; unrelated conflicts do not
        poison a conversion. Lexical alternatives must agree as well.
        """
        starts, ends = names(start), names(goal)
        if not starts or not ends:
            return None
        if len(starts) == 1 and starts == ends:
            return Fraction(1)  # the same exact unit, independent of conversions
        graph = defaultdict(list)
        for large, held in self.holds.items():
            if not thinking.goes_on():
                return None
            for small in held:
                for times in self.rates(large, small):
                    if type(times) not in (int, Fraction) or times <= 0:
                        return None  # malformed direct in-memory coefficient
                    times = Fraction(times)
                    graph[large].append((small, times))
                    graph[small].append((large, 1 / times))
        visited = set()
        values = set()
        for seed in sorted(starts):
            if seed in visited:
                continue
            reached = {seed: Fraction(1)}
            frontier = [seed]
            consistent = True
            for _ in range(_STEPS):
                grown = []
                for at in frontier:
                    if not thinking.goes_on():
                        return None
                    for other, scale in graph[at]:
                        value = reached[at] * scale
                        if other in reached:
                            if reached[other] != value:
                                consistent = False
                        else:
                            reached[other] = value
                            grown.append(other)
                if not grown:
                    break  # all reciprocal edges of the reached component checked
                frontier = grown
            else:
                return None  # unexamined frontier; no complete consistency proof
            visited.update(reached)
            goals = ends & reached.keys()
            if goals:
                if not consistent:
                    return None
                values.update(reached[e] / reached[a] for a in starts & reached.keys() for e in goals)
                if len(values) > 1:
                    return None
        return next(iter(values)) if len(values) == 1 else None


def ladder(lines: Iterable[str]) -> Ladder:
    made = Ladder()
    for line in lines:
        made.told(line)
    return made


# --- what is asked ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Asked:
    """The measures of a request, and the words between them."""

    amounts: tuple[tuple[Fraction, str, str], ...]  # how many, of what, as it was said
    wanted: str | None  # «сколько |минут|»
    words: frozenset[str]


def heard(line: str, known: Ladder) -> Asked | None:
    tokens = _TOKEN.findall(line)
    amounts, words, wanted, i = [], set(), None, 0
    asks = any(lemma(t)[0] == _HOW_MANY for t in tokens if t[0].isalpha())
    while i < len(tokens):
        token = tokens[i]
        if not token[0].isalnum():
            i += 1
            continue
        many = number(token)
        if many is not None:
            if i + 1 >= len(tokens) or not known.known(tokens[i + 1]):
                return None  # (a number of something else)
            amounts.append((many, tokens[i + 1], f"{token} {tokens[i + 1]}"))
            i += 2
            continue
        if known.known(token) and lemma(token)[1] not in {"preposition", "conjunction"}:
            if asks and wanted is None and _after_how_many(tokens, i):
                wanted = token
            elif not asks and amounts and wanted is None and "или" not in words:
                wanted = token  # («переведи 5 минут в |секунды|»)
            else:
                amounts.append((Fraction(1), token, token))
        else:
            words.add(lemma(token)[0])
        i += 1
    return Asked(tuple(amounts), wanted, frozenset(words)) if amounts else None


def _after_how_many(tokens: Sequence[str], at: int) -> bool:
    """«сколько будет |часов|», «сколько в минуте |секунд|»: only a small word may stand between,
    or where they are looked for, which is not what is counted."""
    before = [lemma(t) for t in tokens[max(0, at - 4):at] if t[0].isalpha()][-3:]
    if before and before[-1][1] == "preposition":
        return False
    if len(before) > 2 and before[-2][1] == "preposition":
        return before[-3][0] == _HOW_MANY
    return _HOW_MANY in [word for word, _ in before[-2:]]


_WAYS = {"larger": max, "smaller": min}


@dataclass
class Lesson:
    """The words such requests are made of, and what those words ask for."""

    turned: set[str] = field(default_factory=set)
    ways: dict[str, set[str]] = field(default_factory=dict)

    def way(self, words: Iterable[str]) -> str | None:
        """Which of two is asked for: what every telling word of the request says."""
        if not all(w in self.ways for w in words):
            return None
        left = set(_WAYS).intersection(*(self.ways[w] or set(_WAYS) for w in words))
        return left.pop() if len(left) == 1 else None


def _compared(asked: Asked, known: Ladder) -> dict[str, str] | None:
    if asked.wanted is not None or len(asked.amounts) != 2:
        return None
    (one, unit, said), (other, by, as_said) = asked.amounts
    if (step := known.goes(unit, by)) is None or one * step == other:
        return None
    held = [(one * step, said), (other, as_said)]
    return {name: do(held)[1] for name, do in _WAYS.items()}


def _turned(asked: Asked, known: Ladder) -> Fraction | None:
    if asked.wanted is None or len(asked.amounts) != 1:
        return None
    many, unit, _ = asked.amounts[0]
    step = known.goes(unit, asked.wanted)
    return None if step is None else many * step


def learn(cases: Iterable[tuple[str, str]], known: Ladder) -> Lesson:
    self = Lesson()
    for request, answer in cases:
        if (asked := heard(request, known)) is None:
            continue
        if (got := _turned(asked, known)) is not None:
            if got == Fraction(answer.replace(",", ".")):
                self.turned |= asked.words
        elif (two := _compared(asked, known)) is not None:
            right = {name for name, said in two.items() if said == answer}
            for word in asked.words:
                self.ways[word] = self.ways.get(word, set(_WAYS)) & right
    return self


# --- answering -------------------------------------------------------------------------------


def _lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def shipped() -> Path:
    return _ROOT / "books" / "measured" / "measures.txt"


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "measures.txt"


def lesson() -> tuple[Lesson, tuple[str, ...]] | None:
    paths = shipped(), shipped().with_name("calendar.txt"), lesson_path()
    try:
        return _learnt(*paths, *(p.stat().st_mtime_ns for p in paths))
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(told: Path, months: Path, asked: Path, *_changed: int) -> tuple[
        Lesson, tuple[str, ...]]:
    lines = (*_lines(told), *_lines(months))
    return learn((tuple(line.rsplit("|", 1)) for line in _lines(asked)), ladder(lines)), lines


def so_many(many: Fraction, unit: str) -> str:
    """«180 секунд», «1,5 часа»."""
    from debilgi.reckoning.grid import _count_of
    from debilgi.reckoning.shares import told

    if many.denominator != 1:
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        form = DEFAULT_MORPHOLOGY.inflect(_name(unit), case="genitive", number="singular")
        return f"{told(many)} {form or unit}"
    if (last := abs(int(many)) % 100) % 10 in {0, 5, 6, 7, 8, 9} or 10 < last < 15:
        return f"{int(many)} {unit}"  # (as it was asked: «сколько |лет|»)
    return _count_of(int(many), _name(unit))


def _name(unit: str) -> str:
    best, sort = lemma(unit)
    found = names(unit)
    return best if sort == "noun" and best in found else min(
        (n for n in found if n[0] != _NEW), default=unit)


def is_measure(word: str) -> bool:
    """«3 |литра|» are of something, «8 |яблок|» are the things themselves."""
    return (held := lesson()) is not None and _shipped(held[1]).known(word)


def ladder_of() -> Ladder:
    """The steps the developers told of."""
    return Ladder() if (held := lesson()) is None else _shipped(held[1])


@lru_cache(maxsize=2)
def _shipped(told: tuple[str, ...]) -> Ladder:
    return ladder(told)


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    if (held := lesson()) is None:
        return None
    knows, told = held
    known = ladder((*told, *(s for line in before[-_BACK:] for s in re.split(
        r"(?<=[.!?])\s+", line))))
    if (request := heard(asked, known)) is None:
        return None
    if (got := _turned(request, known)) is not None:
        return f"{so_many(got, request.wanted)}." if request.words <= knows.turned else None
    if (two := _compared(request, known)) is None or (way := knows.way(request.words)) is None:
        return None
    said = two[way]
    return f"{said[:1].upper()}{said[1:]}."


__all__ = ["Ladder", "answered", "heard", "ladder", "learn", "lesson", "names", "number"]
