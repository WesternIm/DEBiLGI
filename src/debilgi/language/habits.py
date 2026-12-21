"""Habits of a person (``DEBILGI_THOUGHT_HABITS``): an expectation built from what they told of
themselves, and the surprise when a day goes otherwise.

A habit is a doing a person told of themselves, the same doing with the same things, on several
different days at the same time of day (the day in four quarters of the person's calendar day).
It is an expectation for that time of day. When the person tells another doing at that time of
day, and has not told the habit that day, the turn goes against the expectation: the agent is
surprised, and what it asks about is the habit itself («Ты не играешь в доту?»). Nothing names
a doing, a time word or a reply: the doings and their times come from the person's own words.

What the person says back revises the expectation. A day they say they did not do it («нет»,
«сегодня не играю») is a day against the habit; a day they say nothing of it is no evidence
either way («я читаю книгу» does not mean «я не играю»). The expectation is the chance of the
next day from the days for and against (Laplace); one day against is an exception, days against
make it fade, and when it is no likelier than not it is no longer an expectation. A day they
already said they do not do it today is no surprise.

Which words signal that a doing ended and which that it is only off for a day is not named
either: it is learned from what came after people's words on the server (:func:`learn_signals`).
If after «больше не …» people did not go back to the doing, the next «больше не …» ends a habit
at once; if after «сегодня не …» they did, «сегодня не …» stays one day off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from zoneinfo import ZoneInfo

from debilgi.language.productive_nlg import ClauseThought

# independent days that make a doing a habit: one is a word, two may be chance
_DAYS = 3
_QUARTER_HOURS = 6


@dataclass(frozen=True, slots=True)
class Surprise:
    """What the person usually does at this time of day, and what they told instead."""

    habit: ClauseThought
    told: ClauseThought
    days: int
    sources: tuple[str, ...]
    # how sure the expectation was that the habit holds today: of the days the person said they
    # did it or did not, the chance of the next such day (Laplace's rule of succession: three
    # days out of three is 4/5, not certainty)
    expected: float = 0.0
    # the days the person said they did not do it
    against: int = 0

    @property
    def bits(self) -> float:
        """How surprising it would be that the habit does not hold today: −log₂(1 − expected)."""
        return -math.log2(max(1e-9, 1.0 - self.expected))


def _key(thought: ClauseThought) -> tuple:
    """The doing with its things, the one who does it left out (it is always the person)."""
    return (thought.predicate.lemma, tuple(sorted(
        (d.role, d.argument.head.lemma, d.argument.preposition or "")
        for d in thought.dependencies if d.role != "subject"
        and d.argument.head.part_of_speech != "adverb")))


def _about(thought: ClauseThought, key: tuple) -> bool:
    """The thought speaks of the doing ``key``: the same doing, with no thing the habit lacks
    («сегодня не играю» of «я играю в доту»: the thing is left out, not changed)."""
    own = _key(thought)
    return own[0] == key[0] and set(own[1]) <= set(key[1])


def _local(moment: str | datetime, zone: str | None) -> datetime:
    when = moment if isinstance(moment, datetime) else datetime.fromisoformat(moment)
    return when.astimezone(ZoneInfo(zone)) if zone else when


def _quarter(when: datetime) -> int:
    return when.hour // _QUARTER_HOURS


def _said(thought: ClauseThought) -> bool:
    return (thought.clause_kind == "statement"
            and dict(thought.predicate.features).get("tense", "present") != "future")


def _marks(thought: ClauseThought) -> frozenset:
    """The words of a statement that are neither its doing nor its things: its adverbs
    («сегодня», «больше», «теперь», «ещё»). What each of them signals is not known here; it is
    learned from what came after them (:func:`learn_signals`)."""
    return frozenset(("word", d.argument.head.lemma) for d in thought.dependencies
                     if d.role != "subject" and d.argument.head.part_of_speech == "adverb")


def _bearing(thought: ClauseThought, key: tuple) -> frozenset | None:
    """How a statement of the person bears on their doing ``key``, as the marks it carries:
    the doing said with «не» («сегодня не играю»), the doing's thing with another verb («бросил
    доту», whose verb is then a mark too), another doing («теперь читаю», only if it carries a
    mark). ``None``: it does not bear on it. Which kind it is is returned with the marks."""
    if not _said(thought):
        return None
    own = _key(thought)
    if thought.negated:
        return frozenset({("not",), *_marks(thought)}) if _about(thought, key) else None
    if own[0] == key[0]:
        return None
    if {h for _r, h, _p in own[1]} & {h for _r, h, _p in key[1]}:
        return frozenset({("thing",), ("verb", own[0]), *_marks(thought)})
    marks = _marks(thought)
    return frozenset({("other",), *marks}) if marks else None


def learn_signals(rows_by_person, zone: str | None) -> dict:
    """What the marks of people's words on this server have signalled: for each mark, how often,
    after a statement carrying it that bore on a doing the person had told, the person told the
    doing again on a later day (it went on) or spoke on two later days and never told it again
    (it ended). ``rows_by_person``: person → (thought, time, source) of what they told of
    themselves. Returns mark → (went on, ended). Nothing names a word: the words and what came
    after them are the people's."""
    counts: dict = {}
    for items in rows_by_person.values():
        said = sorted(((_local(m, zone), t) for t, m, _s in items if _said(t)),
                      key=lambda pair: pair[0])
        for index, (when, thought) in enumerate(said):
            before = [(w, t) for w, t in said[:index] if not t.negated and w < when]
            later = [(w, t) for w, t in said[index + 1:] if w.date() > when.date()]
            later_days = {w.date() for w, _t in later}
            for key in {_key(t) for _w, t in before}:
                marks = _bearing(thought, key)
                if not marks or marks & {("other",)} and len(
                        {w.date() for w, t in before if _key(t) == key
                         and _quarter(w) == _quarter(when)}) < 2:
                    continue
                kind = {("not",), ("thing",), ("other",)}
                went_on = any(not t.negated and _about(t, key) for _w, t in later)
                if not went_on and len(later_days) < 2:
                    continue  # too soon to tell
                for mark in marks - kind:
                    on, ended = counts.get(mark, (0, 0))
                    counts[mark] = (on + went_on, ended + (not went_on))
    return counts


def _ending(marks: frozenset, signals: dict | None) -> float | None:
    """How likely the marks say the doing has ended, from what they signalled before; ``None``:
    none of them has been seen to signal anything. A mark not yet seen to end anything is taken
    to end nothing, as a word with no mark is (one going-on is counted in before any are seen:
    ended / (went on + ended + 1)); several marks are put together as independent evidence."""
    known = [signals[m] for m in marks if signals and m in signals]
    if not known:
        return None
    odds = math.prod(ended / (on + 1) for on, ended in known)
    return odds / (1 + odds)


def surprise(rows, told: tuple[ClauseThought, ...], now: datetime,
             zone: str | None, signals: dict | None = None) -> Surprise | None:
    """``rows``: (thought, source time, source event) of what the person told of themselves
    before, done or not done (``thought.negated``); ``told``: what they tell of themselves in
    this turn; ``signals``: what the marks of words have signalled on this server
    (:func:`learn_signals`). The surprise, or ``None``.

    A day they said they did not do it is one day against the habit. A statement bearing on
    it whose marks have signalled an ending («больше не», «бросил доту», «теперь читаю») makes
    it likely ended: the expectation is the chance that it did not end times what the days for
    and against give. A mark that signalled going on («сегодня») leaves it a day off.
    """
    told = tuple(t for t in told if _said(t))
    doings = tuple(t for t in told if not t.negated)
    if not doings:
        return None
    local_now = _local(now, zone)
    quarter, today = _quarter(local_now), local_now.date()
    days: dict[tuple, set] = {}
    latest: dict[tuple, tuple] = {}
    said_today: list[ClauseThought] = list(told)
    statements: list[tuple] = [(t, local_now) for t in told]
    for thought, moment, source in rows:
        if not _said(thought):
            continue
        when = _local(moment, zone)
        statements.append((thought, when))
        if when.date() == today:
            said_today.append(thought)
        if thought.negated or _quarter(when) != quarter:
            continue
        key = _key(thought)
        days.setdefault(key, set()).add(when.date())
        if key not in latest or moment > latest[key][1]:
            latest[key] = (thought, moment, source)
    # «нет, играю» of «я играю в доту»: a doing said with its things left out is a day of the
    # doing it leaves them out of
    days = {key: set().union(*(d for other, d in days.items() if other[0] == key[0]
                               and set(other[1]) <= set(key[1])))
            for key in days}
    habits = sorted(((len(d - {today}), key) for key, d in days.items()
                     if len(d - {today}) >= _DAYS), reverse=True)
    for count, key in habits:
        if any(_about(t, key) for t in said_today):
            return None  # they said today whether it holds: nothing to be surprised at
        first = min(days[key])
        off: set = set()
        going_on = 1.0
        for thought, when in statements:
            marks = _bearing(thought, key)
            if not marks or when.date() < first or (
                    ("other",) in marks and _quarter(when) != quarter):
                continue
            if ("not",) in marks:
                off.add(when.date())
            ending = _ending(marks, signals)
            if ending is not None:
                going_on *= 1.0 - ending
        no = len(off)
        expected = going_on * (count + 1) / (count + no + 2)
        if expected <= 0.5:
            continue  # faded or ended: no likelier than not
        thought = latest[key][0]
        # the habit is the doing with its things; its marks («сегодня») belong to one telling
        thought = replace(thought, clause_kind="statement", dependencies=tuple(
            d for d in thought.dependencies
            if d.role == "subject" or d.argument.head.part_of_speech != "adverb"))
        sources = tuple(sorted({s for t, m, s in rows
                                if not t.negated and _key(t) == key}))[-_DAYS:]
        return Surprise(thought, doings[0], count, sources, expected, no)
    return None


def track_record(asked, rows, zone: str | None) -> tuple[int, int]:
    """How the agent's own surprises turned out: ``asked`` is (habit, sent time) of its earlier
    surprise questions to the person, ``rows`` what the person told as for :func:`surprise`.
    After a question, the same day, the person said they did not do it (the surprise was right)
    or that they did (it was wrong); an answer that says neither counts for nothing.
    Returns (right, wrong)."""
    right = wrong = 0
    for habit, sent in asked:
        key, when = _key(habit), _local(sent, zone)
        said = [t for t, moment, _source in rows if _said(t) and _about(t, key)
                and (later := _local(moment, zone)) > when and later.date() == when.date()]
        if any(t.negated for t in said):
            right += 1
        elif said:
            wrong += 1
    return right, wrong
