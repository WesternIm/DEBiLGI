"""Following things that have no names, through crossings and out of sight.

Every moment brings an unordered handful of things: where each is (in shares of the window) and how
it looks (numbers with no meaning).  Which of them is which from before has to be worked out.

Given: a thing is in one place at a time, and is likelier found near where it was expected.
Learned by watching alone, with no one telling right from wrong:

* how things move: the next step from the last two (:class:`Motion`), fitted on its own guesses;
* how far such guesses miss, for things at rest and for quick ones, so a miss has a size in bits;
* how often a resting thing sets off, so what is long out of sight is trusted less and less.

Where two readings of a crossing are both possible, both are kept (:class:`Story`), each with its
likelihood, until later moments settle it or do not: then the doubt stays, and is told as doubt.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from operator import itemgetter

STORIES = 40  # how many readings are kept side by side
FAINT = 1e-4  # a reading this much less likely than the best is dropped
_ODDS = -math.log(0.01)  # what a thing's vanishing or a new one's coming costs before any was seen
_FAR = 22.0  # a way this much dearer than another is not followed
_CHANGE = 5.0  # and what it costs that a thing changed its look where it stood


@dataclass(frozen=True, slots=True)
class Seen:
    x: float
    y: float
    look: tuple[float, ...] = ()
    size: tuple[float, float] = (0.0, 0.0)  # how wide and high it looks, nought when not told


@dataclass(frozen=True, slots=True)
class Thing:
    """One thing as it is followed; ``out`` counts the moments it has not been seen."""

    name: int
    path: tuple[tuple[float, float], ...]  # the last three places, the newest last
    look: tuple[float, ...]
    out: int = 0
    lost_at: tuple[float, float] | None = None  # where it was seen last
    beside: tuple[int, ...] = ()  # who was near when it went out of sight, the nearest first
    strange: float = 0.0  # how far its look ever went from its own, in bits
    travelled: float = 0.0
    moved_at: int = -1

    @property
    def place(self) -> tuple[float, float]:
        return self.path[-1]


@dataclass(slots=True)
class Motion:
    """The next step from the last two: ``next = a * last + b * the one before``.

    Starts from knowing nothing (things stay where they are) and is fitted by least squares on
    every step it saw.  ``spread`` is how far the guess missed, kept apart by how quick the step
    was, and ``hand`` how hasty this one scene is beside that.  ``tremble`` is how much a thing at
    rest shakes, told by the quietest fifth of all steps (some things rest some of the time);
    ``leap`` is how far the first step of a thing setting off is.  ``known`` counts how often a
    thing stops where some thing had rested before: there one is looked for that moved unseen.
    """

    learning: bool = True
    foresight: bool = True  # off: a thing is looked for where it was (to measure what this gives)
    xx: list[float] = field(default_factory=lambda: [1.0, 0.0, 1.0])
    xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    spread: dict[int, list[float]] = field(default_factory=dict)
    hand: list[float] = field(default_factory=lambda: [6.0, 6.0])  # this scene's misses to usual
    tremble: float = 0.002
    leap: list[float] = field(default_factory=lambda: [0.0004 * 3, 3.0])
    known: list[float] = field(default_factory=lambda: [1.0, 1.0])  # stops: where one rested, not
    rested: float = 50.0
    set_off: float = 1.0
    seen: int = 0

    @property
    def weights(self) -> tuple[float, float]:
        (p, q, r), (u, v) = self.xx, self.xy
        whole = p * r - q * q
        if not self.foresight or whole <= 1e-18:
            return 0.0, 0.0
        return (u * r - v * q) / whole, (v * p - u * q) / whole

    @staticmethod
    def _steps(path: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:], strict=False)]
        return (steps[-1] if steps else (0.0, 0.0), steps[-2] if len(steps) > 1 else (0.0, 0.0))

    def quick(self, step: tuple[float, float]) -> int:
        """How quick a step is, in doublings; nought is rest."""
        size = math.hypot(*step) / (self.tremble * 4)
        return 0 if size < 1 else 1 + int(math.log2(size))

    def ahead(self, path: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], int]:
        """Where the thing should be next, and how quick it goes."""
        last, before = self._steps(path)
        quick = self.quick(last)
        if not quick:
            return path[-1], 0
        a, b = self.weights
        x, y = path[-1]
        return (x + a * last[0] + b * before[0], y + a * last[1] + b * before[1]), quick

    def miss(self, quick: int) -> float:
        """How far a guess about a thing this quick may be off."""
        if not quick:
            return self.tremble
        total, count = self.spread.get(quick, (0.0, 0.0))
        first = self.tremble * 4 * 2.0 ** quick  # before any was seen, by about its own length
        usual = (total + 3 * first * first) / (count + 3)
        return math.sqrt(max(usual * self.hand[0] / self.hand[1], self.tremble ** 2))

    def feel(self, path: Sequence[tuple[float, float]], there: tuple[float, float]) -> None:
        """How hasty or calm this scene is beside the usual, felt anew each time."""
        guess, quick = self.ahead(path)
        if quick and len(path) == 3:
            off = ((there[0] - guess[0]) ** 2 + (there[1] - guess[1]) ** 2) / 2
            usual = self.miss(quick) ** 2 * self.hand[1] / self.hand[0]
            self.hand = [self.hand[0] * 0.98 + min(off / usual, 9.0), self.hand[1] * 0.98 + 1]

    def learn(self, path: Sequence[tuple[float, float]], there: tuple[float, float]) -> None:
        step = (there[0] - path[-1][0], there[1] - path[-1][1])
        size = math.hypot(*step)
        if size > 0:  # a running fifth part: so many of a shake's steps are under 0.67 of it
            pull = max(0.004, 0.4 / (1 + self.seen / 20))
            self.tremble *= math.exp(pull * 0.2 if size > 0.67 * self.tremble else -pull * 0.8)
        self.seen += 1
        if len(path) < 3:
            return
        last, before = self._steps(path)
        guess, quick = self.ahead(path)
        now = self.quick(step)
        if not quick:
            self.rested += 1
            if now and not self.quick(before):
                self.set_off += 1
                self.leap = [self.leap[0] * 0.99 + size * size / 2, self.leap[1] * 0.99 + 1]
            return
        off = ((there[0] - guess[0]) ** 2 + (there[1] - guess[1]) ** 2) / 2
        entry = self.spread.setdefault(quick, [0.0, 0.0])
        # one wild miss is likelier a mistaken thing than a new way of moving
        usual = self.miss(quick) ** 2 * self.hand[1] / self.hand[0]
        entry[0] = entry[0] * 0.99 + min(off, 9 * usual)
        entry[1] = entry[1] * 0.99 + 1
        size = self.miss(quick)  # a quick step tells no more than a slow one
        for axis in (0, 1):
            p, q, y = last[axis] / size, before[axis] / size, step[axis] / size
            self.xx = [self.xx[0] * 0.999 + p * p, self.xx[1] * 0.999 + p * q,
                       self.xx[2] * 0.999 + q * q]
            self.xy = [self.xy[0] * 0.999 + p * y, self.xy[1] * 0.999 + q * y]

    @property
    def restless(self) -> float:
        """How likely a thing at rest sets off at the next moment."""
        return self.set_off / self.rested

    def loose(self, quick: int, out: int) -> float:
        """How far off a guess may be about a thing unseen for so many moments."""
        return self.miss(quick) * (math.sqrt(1 + out) * (1 + 0.25 * out if quick else 1)
                                   if out else 1)

    def elsewhere(self, path: Sequence[tuple[float, float]], there: tuple[float, float],
                  out: int) -> bool:
        guess, quick = self.ahead(path)
        return math.dist(guess, there) > 4 * self.loose(quick, out)

    def cost(self, path: Sequence[tuple[float, float]], x: float, y: float, out: int = 0,
             rests: Sequence[tuple[float, float]] = ()) -> float:
        """How unlikely it is to find the thing here now, in nats."""
        there, quick = self.ahead(path)
        distance2 = (x - there[0]) ** 2 + (y - there[1]) ** 2
        spread = self.loose(quick, out)
        near = _bell(distance2, spread)
        if out:  # it may have set off unseen, and then it can be anywhere
            share = 1 - (1 - self.restless) ** out * 0.98
            usual = self.known[0] / sum(self.known) if rests else 0.0
            landed = sum(math.exp(-min(_bell((x - a) ** 2 + (y - b) ** 2, self.tremble * 1.5), 600))
                         for a, b in rests) / max(len(rests), 1)
            far = -math.log(max(usual * landed + 1 - usual, 1e-30))
        else:  # it may be given a new push at any moment, at rest or on its way
            leap = math.sqrt(self.leap[0] / self.leap[1])
            here = (x - path[-1][0]) ** 2 + (y - path[-1][1]) ** 2
            far, share = _bell(here, max(leap, 2 * spread)), self.restless
        return -math.log(max((1 - share) * math.exp(-min(near, 600))
                             + share * math.exp(-min(far, 600)), 1e-30))

    def to_dict(self) -> dict[str, object]:
        return {"xx": self.xx, "xy": self.xy, "rested": self.rested, "set_off": self.set_off,
                "seen": self.seen, "tremble": self.tremble, "leap": self.leap, "known": self.known,
                "spread": {str(k): v for k, v in self.spread.items()}}

    @classmethod
    def from_dict(cls, kept: dict) -> Motion:
        rest = {k: v for k, v in kept.items() if k != "spread"}
        return cls(**rest, spread={int(k): list(v) for k, v in kept["spread"].items()})


@dataclass(frozen=True, slots=True)
class Story:
    """One reading of everything seen so far: which thing is which, and how likely all of it is."""

    things: tuple[Thing, ...]
    cost: float = 0.0  # in nats; less is likelier

    def named(self, name: int) -> Thing | None:
        return next((t for t in self.things if t.name == name), None)


def _bell(distance2: float, spread: float) -> float:
    """The cost of a place this far from the expected one (two axes, in nats).

    One guess in twenty is let to miss four times as far: what was learned of quiet moves must not
    make a quick one look impossible.
    """
    near = distance2 / (2 * spread * spread)
    flat = 2 * math.pi * spread * spread
    if near > 9600:
        return math.log(flat) + 600.0
    return math.log(flat) - math.log(0.95 * math.exp(-near) + 0.003125 * math.exp(-near / 16))


class Sight:
    def __init__(self, motion: Motion | None = None) -> None:
        self.motion = motion or Motion()
        self.look_spread = 0.05
        self.start()

    def start(self) -> None:
        """A new scene: what is known of moving stays, what was where is gone."""
        self.now = 0
        self.stories: list[Story] = [Story(())]
        self._next = 0
        self.motion.hand = [6.0, 6.0]
        self.strain = 0.0  # how much of what it saw it had not expected, in nats
        self.rests: list[tuple[float, float]] = []  # where things were seen at rest

    # -- one moment -----------------------------------------------------------------------------
    def watch(self, frame: Iterable[Seen]) -> None:
        frame = tuple(frame)
        grown: list[tuple[float, Story, tuple[int, ...]]] = []
        known: dict[tuple, list[tuple[float, int]]] = {}
        for story in self.stories:
            grown.extend(self._readings(story, frame, known))
        best = min(cost for cost, _, _ in grown)
        kept: dict[tuple, tuple[float, Story, tuple[int, ...]]] = {}
        for cost, story, taken in sorted(grown, key=lambda g: g[0]):
            if cost > best - math.log(FAINT):
                break
            key = self._alike(story, taken)
            if key in kept:  # two ways to the same end: their chances add up
                other = kept[key]
                kept[key] = (-math.log(math.exp(best - other[0]) + math.exp(best - cost)) + best,
                             *other[1:])
            elif len(kept) < STORIES:
                kept[key] = (cost, story, taken)
        chosen = sorted(kept.values(), key=lambda g: g[0])
        self._learn(chosen, frame)
        least = chosen[0][0]
        if self.now > 1:
            usual = len(self.stories[0].things) * math.log(2 * math.pi * self.motion.tremble ** 2)
            self.strain += max(0.0, least - usual - 4 * len(self.stories[0].things))
        self.stories = [replace(s, cost=c - least, things=self._moved(s, taken, frame))
                        for c, s, taken in chosen]
        self._next += len(frame)
        self.now += 1

    def _readings(self, story: Story, frame: tuple[Seen, ...], known: dict) -> list:
        """The likeliest ways to say which seen thing is which of the story's things."""
        partial: list[tuple[float, tuple[int, ...]]] = [(story.cost, ())]
        for thing in story.things:
            key = (thing.path, thing.look, thing.out)
            ways = known.get(key)
            if ways is None:  # stories mostly agree on a thing, so it is weighed once
                ways = [(_ODDS if not thing.out else 0.05, -1),
                        *((self._cost(thing, seen), i) for i, seen in enumerate(frame))]
                least = min(ways)[0]
                ways = known[key] = sorted(w for w in ways if w[0] < least + _FAR)
            following = [(cost + more, (*taken, i)) for cost, taken in partial for more, i in ways
                         if i < 0 or i not in taken]
            if not following:  # every place it could be is another's: it is out of sight
                following = [(cost + _ODDS, (*taken, -1)) for cost, taken in partial]
            following.sort(key=itemgetter(0))
            limit = following[0][0] + _FAR
            partial = [p for p in following[: STORIES * 2] if p[0] < limit]
        new = 0.0 if not story.things else _ODDS + 3
        return [(cost + new * (len(frame) - sum(i >= 0 for i in taken)), story, taken)
                for cost, taken in partial]

    def _cost(self, thing: Thing, seen: Seen) -> float:
        look = sum((a - b) ** 2 for a, b in zip(thing.look, seen.look, strict=True))
        look_cost = min(look / (2 * self.look_spread ** 2), _CHANGE)
        return self.motion.cost(thing.path, seen.x, seen.y, thing.out,
                                self.rests) + look_cost

    @staticmethod
    def _alike(story: Story, taken: tuple[int, ...]) -> tuple:
        """What tells two readings apart from here on: where the things worth remembering are."""
        at = {t.name: i for t, i in zip(story.things, taken, strict=True)}
        marks = [(t.name, i, tuple(at.get(b, -2) for b in t.beside[:2]))
                 for t, i in zip(story.things, taken, strict=True) if t.out or i < 0]
        strange = max(story.things, key=lambda t: t.strange, default=None)
        # what went on lately still decides how the next moments are read
        fresh = tuple(sorted((i, round(t.path[-1][0], 2), round(t.path[-1][1], 2))
                             for t, i in zip(story.things, taken, strict=True) if i >= 0))
        return (tuple(marks), at[strange.name] if strange and strange.strange > 10 else -3, fresh)

    def _learn(self, chosen: list, frame: tuple[Seen, ...]) -> None:
        # only where there is no doubt who is who
        if len(chosen) > 1 and chosen[1][0] - chosen[0][0] < 3:
            return
        _, story, taken = chosen[0]
        for thing, i in zip(story.things, taken, strict=True):
            if i >= 0 and not thing.out:
                there = (frame[i].x, frame[i].y)
                self.motion.feel(thing.path, there)
                if self.motion.learning:
                    self.motion.learn(thing.path, there)
        for thing, i in zip(story.things, taken, strict=True):
            if i >= 0 and not thing.out and len(thing.path) == 3:
                self._stops(thing, (frame[i].x, frame[i].y))

    def _stops(self, thing: Thing, there: tuple[float, float]) -> None:
        """A thing that lay still for two steps rests: a new place, or one known to be rested at."""
        a, b, c = thing.path
        if self.motion.quick((c[0] - b[0], c[1] - b[1])) or self.motion.quick(
                (there[0] - c[0], there[1] - c[1])):
            return
        near = any(math.dist(there, rest) < self.motion.tremble * 5 for rest in self.rests)
        if self.motion.learning and self.motion.quick((b[0] - a[0], b[1] - a[1])):
            self.motion.known[not near] += 1
        if not near:
            self.rests.append(there)

    def _moved(self, story: Story, taken: tuple[int, ...], frame: tuple[Seen, ...]) -> tuple:
        things = []
        places = {t.name: (frame[i].x, frame[i].y) if i >= 0 else t.place
                  for t, i in zip(story.things, taken, strict=True)}
        for thing, i in zip(story.things, taken, strict=True):
            if i < 0:
                there, _ = self.motion.ahead(thing.path)
                there = (min(max(there[0], 0.0), 1.0), min(max(there[1], 0.0), 1.0))
                if not thing.out:
                    seen = [n for n, j in zip((t.name for t in story.things), taken, strict=True)
                            if j >= 0]
                    x, y = thing.place
                    seen.sort(key=lambda n: math.hypot(places[n][0] - x, places[n][1] - y))
                    thing = replace(thing, lost_at=thing.place, beside=tuple(seen[:3]))
                things.append(replace(thing, path=(*thing.path[-2:], there), out=thing.out + 1))
                continue
            seen = frame[i]
            step = math.hypot(seen.x - thing.place[0], seen.y - thing.place[1])
            look = sum((a - b) ** 2 for a, b in zip(thing.look, seen.look, strict=True))
            bits = look / (2 * self.look_spread ** 2) / math.log(2)
            went = bool(self.motion.quick((step, 0.0)))
            path = (*thing.path[-2:], (seen.x, seen.y))
            if thing.out and self.motion.elsewhere(thing.path, path[-1], thing.out):
                path = path[-1:]  # how it got there was not seen, so it says nothing of its way
            things.append(replace(
                thing, path=path, out=0, lost_at=None, beside=(),
                strange=max(thing.strange, bits), travelled=thing.travelled + step * went,
                moved_at=self.now if went else thing.moved_at))
        left = set(range(len(frame))) - set(taken)
        for i in sorted(left):
            seen = frame[i]
            things.append(Thing(self._next + i, ((seen.x, seen.y),), seen.look))
        return tuple(things)

    # -- what it makes of it ----------------------------------------------------------------------
    def weighed(self) -> list[tuple[float, Story]]:
        """The readings still open, each with its share of belief."""
        shares = [math.exp(-s.cost) for s in self.stories]
        whole = sum(shares)
        return [(share / whole, story) for share, story in zip(shares, self.stories, strict=True)]
