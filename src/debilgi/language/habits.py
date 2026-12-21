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


def surprise(rows, told: tuple[ClauseThought, ...], now: datetime,
             zone: str | None) -> Surprise | None:
    """``rows``: (thought, source time, source event) of what the person told of themselves
    before, done or not done (``thought.negated``); ``told``: what they tell of themselves in
    this turn. The surprise, or ``None``."""
    told = tuple(t for t in told if _said(t))
    doings = tuple(t for t in told if not t.negated)
    if not doings:
        return None
    local_now = _local(now, zone)
    quarter, today = _quarter(local_now), local_now.date()
    days: dict[tuple, set] = {}
    latest: dict[tuple, tuple] = {}
    said_today: list[ClauseThought] = list(told)
    against: list[tuple] = []
    for thought, moment, source in rows:
        if not _said(thought):
            continue
        when = _local(moment, zone)
        if when.date() == today:
            said_today.append(thought)
        if thought.negated:
            against.append((thought, when.date()))
            continue
        if _quarter(when) != quarter:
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
        no = len({day for t, day in against if day != today and _about(t, key)})
        expected = (count + 1) / (count + no + 2)
        if expected <= 0.5:
            continue  # faded: no likelier than not
        thought = latest[key][0]
        sources = tuple(sorted({s for t, m, s in rows
                                if not t.negated and _key(t) == key}))[-_DAYS:]
        return Surprise(replace(thought, clause_kind="statement"), doings[0], count, sources,
                        expected, no)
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
