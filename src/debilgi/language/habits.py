"""Habits of a person (``DEBILGI_THOUGHT_HABITS``): an expectation built from what they told of
themselves, and the surprise when a day goes otherwise.

A habit is a doing a person told of themselves, the same doing with the same things, on several
different days at the same time of day (the day in four quarters of the person's calendar day).
It is an expectation for that time of day. When the person tells another doing at that time of
day, and has not told the habit that day, the turn goes against the expectation: the agent is
surprised, and what it asks about is the habit itself («Ты не играешь в доту?»). Nothing names
a doing, a time word or a reply: the doings and their times come from the person's own words.
"""

from __future__ import annotations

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
    # how sure the expectation was that the habit holds today: of the days the person told any
    # doing at this time of day, the days they told the habit, as the chance of the next such
    # day (Laplace's rule of succession: three days out of three is 4/5, not certainty)
    expected: float = 0.0


def _key(thought: ClauseThought) -> tuple:
    """The doing with its things, the one who does it left out (it is always the person)."""
    return (thought.predicate.lemma, tuple(sorted(
        (d.role, d.argument.head.lemma, d.argument.preposition or "")
        for d in thought.dependencies if d.role != "subject"
        and d.argument.head.part_of_speech != "adverb")))


def _local(moment: str | datetime, zone: str | None) -> datetime:
    when = moment if isinstance(moment, datetime) else datetime.fromisoformat(moment)
    return when.astimezone(ZoneInfo(zone)) if zone else when


def _quarter(when: datetime) -> int:
    return when.hour // _QUARTER_HOURS


def _doing(thought: ClauseThought) -> bool:
    return (thought.clause_kind == "statement" and not thought.negated
            and dict(thought.predicate.features).get("tense", "present") != "future")


def surprise(rows, told: tuple[ClauseThought, ...], now: datetime,
             zone: str | None) -> Surprise | None:
    """``rows``: (thought, source time, source event) of what the person told of themselves
    before; ``told``: the doings of themselves in this turn. The surprise, or ``None``."""
    told = tuple(t for t in told if _doing(t))
    if not told:
        return None
    local_now = _local(now, zone)
    quarter, today = _quarter(local_now), local_now.date()
    days: dict[tuple, set] = {}
    latest: dict[tuple, tuple] = {}
    told_today: set = set()
    for thought, moment, source in rows:
        if not _doing(thought):
            continue
        when = _local(moment, zone)
        key = _key(thought)
        if when.date() == today:
            told_today.add(key)
        if _quarter(when) != quarter:
            continue
        days.setdefault(key, set()).add(when.date())
        if key not in latest or moment > latest[key][1]:
            latest[key] = (thought, moment, source)
    now_keys = {_key(t) for t in told}
    habits = [(len(d - {today}), key) for key, d in days.items() if len(d - {today}) >= _DAYS]
    any_day = set().union(*days.values()) - {today} if days else set()
    for count, key in sorted(habits, reverse=True):
        if key in now_keys or key in told_today:
            return None  # the habit holds today
        thought = latest[key][0]
        sources = tuple(sorted({s for t, m, s in rows if _key(t) == key}))[-_DAYS:]
        return Surprise(replace(thought, clause_kind="statement"), told[0], count, sources,
                        (count + 1) / (len(any_day) + 2))
    return None
