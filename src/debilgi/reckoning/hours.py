"""When and how long (``DEBILGI_THOUGHT_TIME``): points on a line and the lengths between them.

«в 18:30» and «3 марта» are points, «2 часа» a length. There are few things to do with them: go on
from a point by a length, go back, see how far two are apart, see which is the first and which the
last. Which one a question asks for is learnt from a lesson of stories with answers: each word may
mean only what every story with it came out by. How long a day, an hour or a month is, is not
here: it is asked of the ladder of measures and of the round of months, and those were told it.
"""

from __future__ import annotations

import calendar
import os
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.reckoning import measures, rounds
from debilgi.reckoning.measures import lemma, names, number

ENV_LESSON = "DEBILGI_HOURS_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_BACK = 12
_TOKEN = re.compile(r"\d{1,2}:\d\d|\d+|[^\W\d_]+(?:-[^\W\d_]+)*")
_AT = frozenset({"в", "во", "к", "с", "со", "до", "от"})


@dataclass(frozen=True)
class Line:
    """What one sentence tells of time."""

    points: tuple[tuple[str, Fraction], ...]  # («clock», minutes) or («date», days)
    lengths: tuple[Fraction, ...]  # minutes
    who: str | None  # the one it is told of, as written
    things: frozenset[str]  # every name in it
    words: frozenset[str]
    unit: str | None = None  # «сколько |минут|»
    literal_errors: tuple[str,...] = ()
    clock_literals: tuple = ()


class Times:
    """The measures and the round of months a sentence is understood with."""

    def __init__(self, told: Iterable[str]) -> None:
        told = tuple(told)
        self.ladder = measures.ladder(told)
        self.rows = rounds.Rows()
        if (held := rounds.lesson()) is not None:
            for line in told:
                held[0].told(line, self.rows)

    def minutes(self, unit: str) -> Fraction | None:
        return self.ladder.goes(unit, "минута")

    def day_of(self, day: int, month: str, year: int | None) -> Fraction | None:
        """How many days in, counted from the first month there is."""
        one = self.rows.one(month)
        if one is None or (long := self._long(one, year)) is None or not 1 <= day <= long:
            return None
        before, at = 0, self.rows.one("январь")
        for _ in range(12):
            if at == one:
                return Fraction(before + day)
            if at is None or (held := self._long(at, year)) is None:
                return None
            before += held
            at = self.rows.step(at, 1)
        return None

    def _long(self, month: str, year: int | None) -> int | None:
        found = {many for name in names(month) for many in self.ladder.rates(name, "день")}
        if len(found) != 1:
            return None
        many = found.pop()
        if many <= 0 or many != int(many):
            return None  # do not truncate an asserted fractional calendar length
        return int(many) + (
            year is not None and calendar.isleap(year) and month == "февраль")


def _of_which(word: str) -> bool:
    """«сколько будет |времени|», but «во сколько приехал |поезд|»."""
    cases = {r.case for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.part_of_speech == "noun"}
    return "genitive" in cases and "nominative" not in cases


def heard(sentence: str,times: Times,*,exact_literals:bool=False) -> Line:
    if exact_literals:
        from debilgi.reckoning.time_literal import TOKEN,literal
        spans=tuple(TOKEN.finditer(sentence));tokens=[m.group() for m in spans]
    else:
        tokens=_TOKEN.findall(sentence)
    literal_errors=[];clock_literals=[]
    points, lengths, things, words = [], [], [], set()
    who = unit = None
    doing = any(lemma(t)[1] == "verb" for t in tokens if t[0].isalpha())
    i = 0
    while i < len(tokens):
        token, last = tokens[i], tokens[i - 1].casefold() if i else ""
        after = tokens[i + 1] if i + 1 < len(tokens) else ""
        if ":" in token:
            if exact_literals:
                found=literal(token,spans[i].start())
                left=sentence[spans[i].start()-1] if spans[i].start() else ""
                right=sentence[spans[i].end()] if spans[i].end()<len(sentence) else ""
                if found is None or any(c and (c.isalnum() or c in "_+-") for c in (left,right)):
                    literal_errors.append(token)
                else:
                    clock_literals.append(found)
                    points.append(("clock",found.seconds/60))
            else:
                hour, minute = map(int, token.split(":"))
                if hour < 25 and minute < 60:
                    points.append(("clock", Fraction(hour * 60 + minute)))
            i += 1
            continue
        if exact_literals and token[:1] in ("+","-") and len(token)>1 and token[1].isdigit():
            literal_errors.append(token);i+=1;continue
        many = number(token)
        if exact_literals and token[0].isdigit() and many is None:
            literal_errors.append(token);i+=1;continue
        if many is not None and after and after[0].isalpha():
            year = tokens[i + 2] if i + 2 < len(tokens) else ""
            year = int(year) if re.fullmatch(r"\d{4}", year) else None
            if (not exact_literals or many.denominator==1) and (day := times.day_of(int(many), after, year)) is not None and lemma(after)[
                    0] != "день":
                points.append(("date", day, year))
                i += 2 + (year is not None)
                continue
            if exact_literals:
                # A named calendar month after a number denotes a date
                # candidate, not that many copies of the month's duration.
                # Preserve an unresolved/invalid date instead of coercion.
                month=times.rows.one(after)
                if month is not None and times._long(month,year) is not None:
                    literal_errors.append(f"{token} {after}" + (f" {year}" if year is not None else ""))
                    i+=2+(year is not None)
                    continue
            if (one := times.minutes(after)) is not None:
                here = many * one
                at = last in _AT and last != "за" or not doing and "?" not in sentence
                i += 2
                # («в 7 часов 20 минут»)
                if i + 1 < len(tokens) and (more := number(tokens[i])) is not None and (
                        less := times.minutes(tokens[i + 1])) is not None and less < one:
                    here += more * less
                    i += 2
                if at and here <= 1440:
                    points.append(("clock", here))
                else:
                    lengths.append(here)
                continue
        if token[0].isalpha():
            word, sort = lemma(token)
            # («Сколько |будет| времени»: what is asked of may stand past a doing)
            asks = [lemma(t) for t in tokens[max(i - 2, 0) : i]]
            ask = asks[-1][0] if asks else ""
            if len(asks) == 2 and asks[1][1] == "verb" and asks[0][0] == "сколько" and _of_which(token):
                ask = "сколько"
            if unit is None and ask == "сколько" and names(token) and (
                    times.minutes(token) is not None):
                unit = token
            elif ask in rounds._ASKS and sort == "noun" and names(token):
                pass  # («который |час|», «какой |поезд|»: of what kind)
            elif sort == "noun" or token[0].isupper() and i and names(token):
                things.append(word)
                if who is None and last not in _AT:
                    who = token
            else:
                words.add(word)
        i += 1
    return Line(tuple(points), tuple(lengths), who, frozenset(things), frozenset(words), unit,tuple(literal_errors),tuple(clock_literals))


# --- what may be done with them --------------------------------------------------------------


def _ways(asked: Line, story: Sequence[Line]) -> dict[str, object]:
    """Everything that comes out of what bears on the question."""
    of_it = [s for s in story if s.things & asked.things] or (
        [] if asked.things else [s for s in story if s.words & asked.words] or [
            s for s in story if not s.things][-1:])
    if any(w in asked.words for s in story if s.points for w in s.words) and (
            len(asked.things) < 2):
        # («Кто пришёл раньше?»: all who came)
        same = [s for s in story if s.points and s.words & asked.words and s.who]
        of_it = of_it if len(same) < 2 else same
    if len(asked.points) > 1:
        of_it = []  # («Сколько минут от 14:20 до 15:05?»: all is in the question)
    points = [(p, s) for s in (*of_it, asked) for p in s.points]
    lengths = [n for s in (*of_it, asked) for n in s.lengths]
    found: dict[str, object] = {}
    kinds = {p[0] for p, _ in points}
    if len(kinds) != 1:
        return found
    kind = kinds.pop()
    if len(points) == 1 and not lengths and kind == "clock":
        found["there"] = points[0][0][1]
    if len(points) == 1 and len(lengths) == 1 and kind == "clock":
        found["on"] = (points[0][0][1] + lengths[0]) % 1440
        found["back"] = (points[0][0][1] - lengths[0]) % 1440
    if len(points) == 2 and not lengths:
        (one, _), (other, _) = points
        apart = other[1] - one[1]
        if kind == "date":
            if one[2] != other[2] or apart < 0 or one[2] is None and one[1] <= 59 < other[1]:
                return found  # (nobody said whether that February is a long one)
            found["apart"] = apart * 1440
        else:
            # (one and the same began and ended: the later told is the later, past midnight too)
            same = points[0][1].things & points[1][1].things
            found["apart"] = apart % 1440 if same else abs(apart)
    if len(points) >= 2 and kind == "clock" and len({s.who for _, s in points}) == len(points):
        held = sorted(((p[1], s.who) for p, s in points if s.who), key=lambda x: x[0])
        if len(held) == len(points) and len({at for at, _ in held}) == len(held):
            found["first"], found["last"] = held[0][1], held[-1][1]
    return found


@dataclass
class Lesson:
    # («раньше»: who was the first, or how much the sooner, by whether «сколько» is asked)
    ways: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    met: Counter = field(default_factory=Counter)

    def way(self, asked: Line, told: frozenset[str], found) -> str | None:
        left, many = set(found), _kind(asked, found)
        if left == {"there"}:
            # («Урок начался в 8:00. Когда начался урок?»: it was told, and no word asks for more)
            return "there" if asked.words and many == "when" and not asked.points and all(
                w in told or self.ways.get((many, w)) == set() for w in asked.words) else None
        if any((many, w) not in self.ways and w not in told for w in asked.words):
            return None
        # (a word met in one story only says less than any that was met in more)
        for word in sorted(asked.words, key=lambda w: -self.met[many, w]):
            may = self.ways.get((many, word))
            if may and (left & may or self.met[many, word] > 1):
                left &= may
        return left.pop() if len(left) == 1 else None


_WHO, _LONG = frozenset({"first", "last"}), frozenset({"apart"})


def _kind(asked: Line, found) -> str:
    """How long, who or when: a word may turn each its own way («приехал позже», «когда приехал»)."""
    return "long" if set(found) & _LONG else "who" if set(found) & _WHO else "when"


def _shape(asked: Line, found: dict) -> dict:
    """Asked how many minutes, a length is meant; asked who, one of those told of."""
    if asked.unit is not None or (
            "сколько" in asked.words and not asked.words & _AT and not set(found) - _LONG):
        return {k: v for k, v in found.items() if k in _LONG}
    return {k: v for k, v in found.items() if k not in _LONG}


def _spelled(way: str, got, asked: Line, times: Times) -> str:
    if way in _WHO:
        return f"{got[:1].upper()}{got[1:]}"
    if way in _LONG and asked.unit is None:
        hour, less = divmod(got, 60)
        return " ".join(measures.so_many(Fraction(n), of) for n, of in (
            (hour, "часов"), (less, "минут")) if n)
    if way in _LONG:
        return measures.so_many(got / times.minutes(asked.unit), asked.unit)
    return f"{int(got) // 60}:{int(got) % 60:02d}"


def _story(text: str,times: Times,*,exact_literals:bool=False) -> tuple[list[Line],Line]:
    before,asked=rounds._split(text)
    story=[heard(s,times,exact_literals=exact_literals) for s in before]
    line=heard(asked,times,exact_literals=exact_literals)
    stands=line.words&{"он"}
    told=next((s for s in reversed(story) if s.who),None)
    if stands and told and not line.things:  # («Во сколько |он| приехал?»)
        line=replace(line,things=told.things,words=line.words-stands)
    return story,line


def learn(cases: Iterable[tuple[str, str]], times: Times) -> Lesson:
    self = Lesson()
    for text, answer in cases:
        story, asked = _story(text, times)
        found = _shape(asked, _ways(asked, story))
        fit = {way for way, got in found.items() if re.match(
            rf"{re.escape(answer)}(?!\d)", _spelled(way, got, asked, times))}
        if fit:
            for word in asked.words:
                at = _kind(asked, found), word
                self.met[at] += 1
                self.ways[at] = self.ways[at] & fit if at in self.ways else set(fit)
    return self


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "hours.txt"


def lesson() -> tuple[Lesson, Times] | None:
    paths = measures.shipped(), rounds.shipped(), lesson_path()
    try:
        return _learnt(*paths, *(p.stat().st_mtime_ns for p in paths))
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(measured: Path, following: Path, asked: Path, *_changed: int):
    times = Times((*measures._lines(measured), *measures._lines(following)))
    return learn((tuple(line.rsplit("|", 1)) for line in measures._lines(asked)), times), times


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    if "?" not in asked or not re.search(r"\d", " ".join((asked, *before[-_BACK:]))) or (
            held := lesson()) is None:
        return None
    knows, times = held
    if "?" not in rounds._split(asked)[1]:
        return None
    from debilgi.config import temporal_coordinate_enabled
    exact=temporal_coordinate_enabled()
    story,request=_story(" ".join((*(rounds_closed(b) for b in before[-_BACK:]),asked)),times,exact_literals=exact)
    if exact and any(line.literal_errors for line in (*story,request)):return None
    found = _shape(request, _ways(request, story))
    told = frozenset(w for s in story for w in s.words)
    if (way := knows.way(request, told, found)) is None:
        return None
    if exact and way not in _WHO|_LONG:
        from debilgi.reckoning.time_literal import format_phase
        include=any(v.seconds_explicit for line in (*story,request) for v in line.clock_literals)
        return format_phase(found[way]*60,include_seconds=include)+"."
    return f"{_spelled(way, found[way], request, times)}."


def rounds_closed(line: str) -> str:
    return line if line.rstrip().endswith((".", "!", "?")) else f"{line.rstrip()}."


__all__ = ["Lesson", "Times", "answered", "heard", "learn", "lesson"]
