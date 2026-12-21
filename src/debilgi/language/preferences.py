"""What the agent likes, learned from its own choices (``DEBILGI_THOUGHT_PREFERENCES``).

The agent holds no ready list of things it likes. Each time it chooses one way of answering
over others, the choice keeps what each way was about. A thing it took more often than the
choices it was offered in would give by chance is a thing it likes; a thing it passed over more
often, one it does not. Only choices count where the thing was in some ways and not in others:
a thing everyone was talking about, so that every way had it, says nothing of the agent's
taste («весь сервер говорит о доте» is not a liking).

How a liking is said is not named either. A verb is one people use for what they like when the
people who say it of a thing («я люблю собак») come back to that thing later, in other words of
their own, more often than people do after their other words about themselves.

What it likes draws its next choices, and so does what talk of a thing still teaches it: a thing
whose last turns brought something new is an interest that grows; one whose turns bring nothing
new any more (learnt, or nothing comes of it) fades, whatever it liked.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

# choices a thing must have been in before the agent says anything of its taste for it
_OFFERED = 3


@dataclass(frozen=True, slots=True)
class Taste:
    """How the agent chose a thing: times taken, times it would have been taken by chance, and
    times it was among the ways open."""

    chosen: int
    expected: float
    offered: int

    @property
    def lift(self) -> float:
        """Taken over chance (Laplace): above 1 it is liked, below 1 passed over."""
        return (self.chosen + 1) / (self.expected + 1)

    @property
    def known(self) -> bool:
        return self.offered >= _OFFERED


def own_choices(choices) -> dict[str, Taste]:
    """``choices``: (the plan key taken, the ways open: [{"plan_key", "terms"}]) of the agent's
    delivered choices. Returns thing → :class:`Taste`."""
    chosen: Counter = Counter()
    expected: Counter = Counter()
    offered: Counter = Counter()
    for taken, ways in choices:
        ways = [w for w in ways if "terms" in w]
        if len(ways) < 2:
            continue
        mine = next((set(w["terms"]) for w in ways if w.get("plan_key") == taken), None)
        if mine is None:
            continue
        everywhere = set.intersection(*(set(w["terms"]) for w in ways))
        for thing in {t for w in ways for t in w["terms"]} - everywhere:
            share = sum(thing in w["terms"] for w in ways) / len(ways)
            offered[thing] += 1
            expected[thing] += share
            chosen[thing] += thing in mine
    return {thing: Taste(chosen[thing], expected[thing], offered[thing]) for thing in offered}


def liking_verbs(said_by_person) -> frozenset:
    """``said_by_person``: person → (verb, things, time, of themselves) of what they said
    (``things``: the lemmas of the nouns of the words). A verb is
    one for liking when, after people say it of a thing about themselves, they come back to that
    thing later with another verb more often than after their other words about themselves.
    Each verb needs two people's tellings."""
    back: Counter = Counter()
    told: Counter = Counter()
    people: dict = {}
    for person, items in said_by_person.items():
        items = sorted(items, key=lambda item: item[2])
        for index, (verb, things, _when, of_self) in enumerate(items):
            if not things or not of_self:
                continue
            later = items[index + 1:]
            returned = any(set(things) & set(other) and v != verb
                           for v, other, _w, _s in later)
            told[verb] += 1
            back[verb] += returned
            people.setdefault(verb, set()).add(person)
    if not told:
        return frozenset()
    base = (sum(back.values()) + 1) / (sum(told.values()) + 2)
    return frozenset(verb for verb in told
                     if len(people[verb]) >= 2 and (back[verb] + 1) / (told[verb] + 2) > base)


@dataclass(frozen=True, slots=True)
class Interest:
    """How talking of a thing has taught the agent: its turns that took the thing up, and how
    many of them the people answered with something new about it (before its next turn there),
    over its last :data:`_RECENT` such turns."""

    visits: int
    taught: int
    base: float

    @property
    def rate(self) -> float:
        return (self.taught + 1) / (self.visits + 2)

    @property
    def lift(self) -> float:
        """Taught over its usual (Laplace): above 1 the thing still teaches it more than talk
        does on the whole; below 1 it has stopped teaching (learnt, or nothing comes of it)."""
        return self.rate / self.base

    @property
    def known(self) -> bool:
        return self.visits >= _OFFERED


# its last turns on a thing that say whether it still teaches: interest follows what talk of
# it gives now, not what it gave once
_RECENT = 5


def interests(visits, learned) -> dict[str, Interest]:
    """``visits``: (time, things, the time of its next turn in that channel or ``None``) of the
    agent's delivered turns; ``learned``: (time, things) of what people said that it did not
    know before (new records). A turn taught it about a thing when something new about that
    thing came before its next turn there. Returns thing → :class:`Interest`."""
    learned = sorted(learned, key=lambda item: item[0])
    per_thing: dict = {}
    for when, things, until in sorted(visits, key=lambda item: item[0]):
        for thing in things:
            taught = any(when < at and (until is None or at <= until) and thing in about
                         for at, about in learned)
            per_thing.setdefault(thing, []).append(taught)
    if not per_thing:
        return {}
    recent = {thing: marks[-_RECENT:] for thing, marks in per_thing.items()}
    total = sum(len(m) for m in recent.values())
    base = (sum(sum(m) for m in recent.values()) + 1) / (total + 2)
    return {thing: Interest(len(m), sum(m), base) for thing, m in recent.items()}


def pull(thing: str, tastes: dict, found: dict) -> float:
    """How much the agent is drawn to a thing: its liking (what it took over chance) and its
    interest (what talk of it still teaches), each as log-odds over the usual, where known."""
    value = 0.0
    taste, interest = tastes.get(thing), found.get(thing)
    if taste is not None and taste.known:
        value += math.log(taste.lift)
    if interest is not None and interest.known:
        value += math.log(interest.lift)
    return value
