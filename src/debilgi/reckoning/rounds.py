"""What comes after what (``DEBILGI_THOUGHT_TIME``): days, months, seasons, whose turn it is.

Told is only what follows what («После вторника идёт среда»), by the developers in a file or by
people in talk. The agent ties the pairs into a row and sees for itself whether the last comes back
to the first; then the row is a round, and going far along it is what is left after its length is
taken away as often as it can be. A row that does not come back has an end, and nothing is known
beyond it.

How people say what follows, and which words ask for the one after, before or so many steps away,
is learnt from a lesson of lines with answers: «завтра» is one step on because every request with
it came out so. Made-up words do as well as days.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from debilgi.language import thinking
from debilgi.reckoning.measures import _TOKEN, _lines, lemma, names, number

ENV_LESSON = "DEBILGI_ROUNDS_LESSON"
ENV_ZONE = "DEBILGI_TIMEZONE"
_ROOT = Path(__file__).resolve().parents[3]
_BACK = 12  # so many lines before are looked at
_FAR = 3  # no word by itself is seen to mean more steps than that
_ASKS = frozenset({"какой", "который", "сколько"})
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def names_it(word: str) -> bool:
    """The word is the very name, in no case and not of many."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return DEFAULT_MORPHOLOGY.knows(word) and any(
        r.part_of_speech == "noun" and r.case == "nominative" and r.number == "singular"
        for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold()))


# --- a row of things -------------------------------------------------------------------------


@dataclass
class Rows:
    """Which one follows which; a thing is all the names it may have."""

    after: dict[str, str] = field(default_factory=dict)
    known_as: dict[str, str] = field(default_factory=dict)
    spelled: dict[str, str] = field(default_factory=dict)  # («воскресенье», as it was told)

    def one(self, word: str, new: bool = False) -> str | None:
        """The thing the word names; a new one is remembered by every name it may have."""
        may = names(word)
        found = {self.known_as[n] for n in may if n in self.known_as}
        if len(found) == 1:
            thing = found.pop()
        elif found or not may or not new:
            return None
        else:
            best, sort = lemma(word)
            thing = best if best in may and sort == "noun" else word.casefold()
        if new:
            for name in may:
                self.known_as.setdefault(name, thing)
            if names_it(word):
                self.spelled[thing] = word.casefold()
        return thing

    def tell(self, first: str, then: str) -> None:
        a, b = self.one(first, True), self.one(then, True)
        if a is not None and b is not None and a != b:
            self.after[a] = b

    def step(self, thing: str, many: int) -> str | None:
        """The one so many steps on (or back); in a round the whole rounds are left out."""
        way = self.after if many >= 0 else {b: a for a, b in self.after.items()}
        met = [thing]
        while len(met) <= abs(many):
            if (on := way.get(met[-1])) is None:
                return None
            if on == thing:
                return met[abs(many) % len(met)]
            if on in met:
                return None
            met.append(on)
        return met[-1]

    def between(self, one: str, other: str) -> int | None:
        met = [one]
        while met[-1] != other:
            if (on := self.after.get(met[-1])) is None or on in met:
                return None
            met.append(on)
        return len(met) - 1


# --- how it is said --------------------------------------------------------------------------


@dataclass(frozen=True)
class Said:
    things: tuple[str, ...]  # words that name a thing of a row
    words: frozenset[str]
    many: int | None  # «через |3| дня»


def _said(line: str, rows: Rows, unit: bool = True) -> Said | None:
    things, words, many = [], set(), None
    tokens = [t for t in _TOKEN.findall(line) if t[0].isalnum()]
    skip = asks = False
    for i, token in enumerate(tokens):
        if skip:
            skip = False
            continue
        if (value := number(token)) is not None:
            if many is not None or value.denominator != 1:
                return None
            many = int(value)
            # (what the steps are called goes with their number)
            skip = unit and i + 1 < len(tokens) and lemma(tokens[i + 1])[1] == "noun"
            continue
        if asks and lemma(token)[1] == "noun":
            asks = False
            continue  # («какой сегодня |день|», «сколько |дней|»: of what kind, not which one)
        asks = asks or lemma(token)[0] in _ASKS
        if rows.one(token) is not None and lemma(token)[1] not in {"preposition", "adverb"}:
            things.append(token)
        else:
            words.add(lemma(token)[0])
    return Said(tuple(things), frozenset(words), many)


def _pair(line: str) -> tuple[list[str], frozenset[str]] | None:
    """Two things and the words around them: a line that may tell an order."""
    tokens = [t for t in _TOKEN.findall(line) if t[0].isalnum()]
    things = [t for t in tokens if t[0].isalpha() and names(t) and lemma(t)[1] not in {
        "preposition", "conjunction", "verb", "adverb", "particle"}]
    if len(things) != 2 or len(tokens) > 5 or "?" in line:
        return None
    return things, frozenset(lemma(t)[0] for t in tokens if t not in things)


@dataclass
class Lesson:
    order: dict[str, set[bool]] = field(default_factory=dict)  # word → is the first said first?
    steps: dict[str, set[int]] = field(default_factory=dict)  # word → so many steps by itself
    ways: dict[str, set[int]] = field(default_factory=dict)  # word by a number → on or back
    counts: set[str] = field(default_factory=set)  # words of «how many steps from … to …»
    days: tuple[tuple[str, str], ...] = ()

    def told(self, line: str, rows: Rows) -> bool:
        if (pair := _pair(line)) is None or not pair[1] or not all(
                w in self.order for w in pair[1]):
            return False
        left = {True, False}.intersection(*(self.order[w] or {True, False} for w in pair[1]))
        if len(left) != 1:
            return False
        first, then = pair[0]
        rows.tell(*((first, then) if left.pop() else (then, first)))
        tokens = _TOKEN.findall(line)
        for word in pair[0]:
            # («После зумы идёт |фыр|»: a new word that nothing goes before is called so)
            at = tokens.index(word)
            if (thing := rows.one(word)) is not None and (
                    at == 0 or lemma(tokens[at - 1])[1] != "preposition"):
                rows.spelled.setdefault(thing, word.casefold())
        return True

    def moved(self, words: Iterable[str], many: int | None) -> int | None:
        """How far the words go from where they start."""
        words = set(words)
        held = self.steps if many is None else self.ways
        if not all(w in held for w in words):
            return None
        whole = set(range(-_FAR, _FAR + 1)) if many is None else {-1, 1}
        left = whole.intersection(*(held[w] or whole for w in words))
        if len(left) != 1:
            return None
        return left.pop() * (1 if many is None else many)


def _split(text: str) -> tuple[list[str], str]:
    parts = [p for p in _SENTENCES.split(text.strip()) if p]
    return parts[:-1], parts[-1]


def learn(lines: Iterable[str], told: Iterable[str]) -> tuple[Lesson, Rows]:
    self, rows, cases = Lesson(), Rows(), []
    for line in lines:
        parts = line.split("|")
        if len(parts) == 3:
            if (pair := _pair(parts[0])) is None:
                continue
            forward = bool(names(pair[0][0]) & names(parts[1]))
            for word in pair[1]:
                self.order[word] = self.order.get(word, {True, False}) & {forward}
        else:
            cases.append(parts)
    for line in told:
        self.told(line, rows)
    kept: dict[bool, list] = {True: [], False: []}
    for text, answer in cases:
        before, asked = _split(text)
        said = _said(asked, rows)
        if said is None:
            continue
        if answer.isdigit():
            if len(said.things) == 2:
                self.counts |= said.words
            continue
        at = said.things[0] if len(said.things) == 1 else None
        if at is None and before and (start := _said(before[-1], rows)) and len(start.things) == 1:
            at = start.things[0]
        goal = rows.one(answer)
        if at is None or goal is None:
            continue
        one = rows.one(at)
        if said.many is None:
            fit = {n for n in range(-_FAR, _FAR + 1) if rows.step(one, n) == goal}
        else:
            fit = {n for n in (-1, 1) if rows.step(one, n * said.many) == goal}
        kept[said.many is not None].append((said.words, fit))
    for many, held in ((False, self.steps), (True, self.ways)):
        for words, fit in kept[many]:
            for word in words:
                held[word] = held[word] & fit if word in held else set(fit)
    return self, rows


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "rounds.txt"


def shipped() -> Path:
    return _ROOT / "books" / "measured" / "calendar.txt"


def lesson() -> tuple[Lesson, tuple[str, ...]] | None:
    paths = shipped(), lesson_path()
    try:
        return _learnt(*paths, *(p.stat().st_mtime_ns for p in paths))
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(told: Path, asked: Path, *_changed: int) -> tuple[Lesson, tuple[str, ...]]:
    lines = tuple(_lines(told))
    return learn(_lines(asked), lines)[0], lines


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    if (held := lesson()) is None or "?" not in asked:
        return None
    knows, told = held
    rows = Rows()
    lines = [s for line in before[-_BACK:] for s in _SENTENCES.split(line)]
    inside, asked = _split(asked)
    if "?" not in asked:
        return None
    for line in (*told, *lines, *inside):
        knows.told(line, rows)
    if (said := _said(asked, rows)) is None:
        return None
    if len(said.things) == 2 and said.many is None and said.words and said.words <= knows.counts:
        one, other = (rows.one(t) for t in said.things)
        steps = rows.between(one, other)
        return None if steps is None else f"{steps}."
    if len(said.things) == 1:
        start, back = said.things[0], 0
    elif not said.things:
        # («Завтра четверг. Какой день сегодня?»: how far that day is from this one)
        start, back = None, 0
        for line in reversed([*lines, *inside]):
            if (day := _said(line, rows)) and len(day.things) == 1 and day.many is None and (
                    day.words and (off := knows.moved(day.words, None)) is not None):
                start, back = day.things[0], off
                break
    else:
        return None
    if start is None or (moved := knows.moved(said.words, said.many)) is None:
        return None
    found = rows.step(rows.one(start), moved - back)
    if found is None:
        return None
    found = rows.spelled.get(found, found)
    return f"{found[:1].upper()}{found[1:]}."


def configured_zone() -> ZoneInfo | None:
    """Explicit native civil zone configuration, never the host's timezone."""
    zone = os.environ.get(ENV_ZONE, "").strip()
    try:
        return ZoneInfo(zone) if zone else None
    except (KeyError, ValueError, OSError):
        return None


def by_the_clock(now: datetime | None = None, *, zone: str | None = None) -> tuple[str, ...]:
    """What the clock on the wall tells, as lines like any other; whose wall it is on, a setting
    says (``DEBILGI_TIMEZONE=Asia/Almaty``). Without it nobody knows what time it is here.
    Explicit zone+source now permit reproducible per-event replay."""
    # A supplied replay anchor must identify an absolute instant; an unaware
    # local datetime would otherwise borrow the host timezone.
    if zone is not None and now is not None and (now.tzinfo is None or now.utcoffset() is None):
        return ()
    try:
        selected = configured_zone() if zone is None else ZoneInfo(zone)
    except (KeyError, ValueError, OSError):
        return ()
    if selected is None or (held := lesson()) is None:
        return ()
    try:
        now = (now or datetime.now(UTC)).astimezone(selected)
    except (KeyError, ValueError, OSError):
        return ()
    rows = Rows()
    for line in held[1]:
        held[0].told(line, rows)
    day = rows.step(rows.one("понедельник") or "", now.weekday())
    return (*((f"Сегодня {rows.spelled.get(day, day)}.",) if day else ()),
            f"Сейчас {now.hour}:{now.minute:02d}.")


__all__ = ["Rows", "answered", "by_the_clock", "learn", "lesson"]
