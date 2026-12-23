"""Acting in time: what to press, how soon, and where it will be when the press gets there.

The mind throws a command and does not steer it: the press lands some moments later, and how many it
has to find out.  Nothing says which looks are to be pressed; that, and how long to go on looking,
comes from plus and minus alone, handed back along the chain of what was seen before them.

Given: a thing is likelier found near where it was expected; looks that are near are one kind; with
a thing one can press it or let it be; the place ahead is some weighing of the last shifts.
Learned: the weights (:class:`Lead`), the body's own delay and how near is near enough
(:class:`Body`), which kinds to press and at what age (:class:`~debilgi.play.habits.Habits`), and
what waiting is worth.  All lengths are in sizes of the thing itself, so no window is learned.
"""

from __future__ import annotations

import json
import math
import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from debilgi.play.habits import Habits
from debilgi.play.sight import Seen

ALIKE = 0.15  # looks nearer than this are one kind
BACK = (1, 2, 4, 8)  # the shifts a place ahead is weighed from
PATIENCE = 0.99  # what an outcome is worth one moment later
FORGET = 3  # moments a thing may be out of sight
ODD = math.log(50)  # so many times likelier must it be that the world has changed
FADED = 0.05  # what is left of old tries then


@dataclass(frozen=True, slots=True)
class Felt:
    """What comes back: a press ``landed``, and whether something was good or bad (or neither)."""

    landed: bool = False
    good: bool | None = None


@dataclass(slots=True)
class Lead:
    """Where a thing will be some moments from now, by how it shifted before.

    For each distance in time its own weights, fitted by least squares on whatever moves in sight.
    With nothing learned a thing is expected where it is.
    """

    sums: dict[tuple[int, int], list[list[float]]] = field(default_factory=dict)
    fits: dict[tuple[int, int], list[float]] = field(default_factory=dict)

    @staticmethod
    def _shifts(path, at: int) -> list[tuple[float, float]]:
        x, y = path[at]
        return [(x - path[at - n][0], y - path[at - n][1]) for n in BACK if at - n >= 0]

    def learn(self, path, ahead: int, size: tuple[float, float]) -> None:
        """The newest place, and what stood ``ahead`` moments before it."""
        at = len(path) - 1 - ahead
        if ahead < 1 or at < 1 or not all(size):
            return
        shifts = self._shifts(path, at)
        n = len(shifts)
        went = (path[-1][0] - path[at][0], path[-1][1] - path[at][1])
        rows = self.sums.setdefault((ahead, n), [
            [0.02 * (i == j) for j in range(n + 1)] for i in range(n)])
        for axis in (0, 1):
            row = [s[axis] / size[axis] for s in shifts]
            fast = 0.05 + sum(v * v for v in row) / n  # a quick thing tells no more than a slow one
            goal = went[axis] / size[axis]
            for i in range(n):
                for j in range(n):
                    rows[i][j] = rows[i][j] * 0.999 + row[i] * row[j] / fast
                rows[i][n] = rows[i][n] * 0.999 + row[i] * goal / fast
        self.fits.pop((ahead, n), None)

    def place(self, path, ahead: int) -> tuple[float, float]:
        shifts = self._shifts(path, len(path) - 1)
        key = (ahead, len(shifts))
        if ahead < 1 or key not in self.sums:
            return path[-1]
        if key not in self.fits:
            self.fits[key] = _solved(self.sums[key])
        return tuple(path[-1][axis] + sum(
            w * s[axis] for w, s in zip(self.fits[key], shifts, strict=True)) for axis in (0, 1))


def _solved(rows: list[list[float]]) -> list[float]:
    rows, n = [list(r) for r in rows], len(rows)
    for i in range(n):
        top = max(range(i, n), key=lambda r: abs(rows[r][i]))
        rows[i], rows[top] = rows[top], rows[i]
        for r in range(n):
            if r != i:
                by = rows[r][i] / rows[i][i]
                rows[r] = [a - by * b for a, b in zip(rows[r], rows[i], strict=True)]
    return [rows[i][n] / rows[i][i] for i in range(n)]


@dataclass(slots=True)
class Body:
    """What the bot found out of itself: how late its presses land and how near is near enough."""

    late: dict[int, float] = field(default_factory=dict)  # moments from order to landing -> times
    near: dict[int, list[float]] = field(default_factory=dict)  # how far off -> [plus, minus]

    @property
    def delay(self) -> int:
        return max(self.late, key=self.late.get) if self.late else 0

    def landed(self, moments: int) -> None:
        self.late = {k: v * 0.7 for k, v in self.late.items() if v > 0.01}
        self.late[moments] = self.late.get(moments, 0.0) + 1

    @staticmethod
    def step(off: float) -> int:
        return min(int(off * 8), 24)  # eighths of the thing's size

    def reach(self, off: float) -> float:
        """The chance that a press this far off still counts; a nearer one is no worse."""
        at = self.step(off)
        plus = 1.0 + sum(p for k, (p, _) in self.near.items() if k >= at)
        minus = 0.5 + sum(m for k, (_, m) in self.near.items() if k <= at)
        return plus / (plus + minus)

    def learn(self, off: float, good: bool, share: float) -> None:
        pair = self.near.setdefault(self.step(off), [0.0, 0.0])
        keep = min(1.0, 40.0 / (sum(pair) + 1e-9))
        pair[:] = [pair[0] * keep + share * good, pair[1] * keep + share * (not good)]


@dataclass(slots=True)
class _Thing:
    path: deque
    look: tuple[float, ...]
    size: tuple[float, float]
    kind: int = -1
    since: int = 0  # when it became this kind
    out: int = 0
    chain: list = field(default_factory=list)  # (moment, what was seen) while it was let be
    drawn: tuple = ()  # the state the last throw of dice was for, and what it said


@dataclass(frozen=True, slots=True)
class Order:
    at: int
    x: float
    y: float
    thing: _Thing
    state: tuple[str, str]
    sure: float


@dataclass(slots=True)
class Reflex:
    lead: Lead = field(default_factory=Lead)
    body: Body = field(default_factory=Body)
    habits: Habits = field(default_factory=Habits)
    kinds: list[tuple[float, ...]] = field(default_factory=list)
    waits: dict[str, list[float]] = field(default_factory=dict)  # state -> [worth, times]
    # (kind, what was done) -> how often it was bad, neither, good; and how odd the last ones were
    past: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    odd: dict[str, float] = field(default_factory=dict)
    learning: bool = True
    steady: bool = True  # what is seen to shift shifts by itself, not by the bot's own turning
    now: int = field(init=False, default=0)
    things: list[_Thing] = field(init=False, default_factory=list)
    orders: deque = field(init=False, default_factory=deque)

    def begin(self) -> None:
        self.now, self.things = 0, []
        self.orders = deque()

    # -- seeing -----------------------------------------------------------------------------------
    def _kind(self, look: tuple[float, ...]) -> int:
        near = min(range(len(self.kinds)), key=lambda i: math.dist(self.kinds[i], look),
                   default=None)
        if near is None or math.dist(self.kinds[near], look) > ALIKE:
            self.kinds.append(look)
            return len(self.kinds) - 1
        return near

    def _see(self, frame: Iterable[Seen]) -> list[_Thing]:
        """Which seen thing is which; gives back those that are gone or are another kind now."""
        frame, changed = list(frame), []
        pairs = sorted((math.hypot((s.x - x) / s.size[0], (s.y - y) / s.size[1])
                        + min(1.0, math.dist(s.look, t.look)), i, j)
                       for i, t in enumerate(self.things)
                       for x, y in (self.lead.place(t.path, 1 + t.out),)
                       for j, s in enumerate(frame))
        mine, taken = {}, set()
        for off, i, j in pairs:
            if off < 3 and i not in mine and j not in taken:
                mine[i] = j
                taken.add(j)
        for i, thing in enumerate(self.things):
            if i not in mine:
                thing.out += 1
                if thing.out == 1:
                    changed.append(thing)
                continue
            seen = frame[mine[i]]
            if thing.out:
                thing.path.clear()
                thing.out = 0
            thing.path.append((seen.x, seen.y))
            thing.look, thing.size = seen.look, seen.size
            if self.learning and self.steady:
                for ahead in {1, self.body.delay}:
                    self.lead.learn(thing.path, ahead, thing.size)
            if (kind := self._kind(seen.look)) != thing.kind:
                thing.kind, thing.since = kind, self.now
                changed.append(thing)
        self.things = [t for t in self.things if t.out < FORGET]
        for j, seen in enumerate(frame):
            if j not in taken:
                self.things.append(_Thing(deque([(seen.x, seen.y)], 24), seen.look, seen.size,
                                          self._kind(seen.look), self.now))
        return changed

    def _state(self, thing: _Thing) -> tuple[str, str]:
        age = self.now - thing.since
        return f"look{thing.kind}", str(age if age < 4 else 2 + age.bit_length())

    # -- one moment -------------------------------------------------------------------------------
    def moment(self, frame: Iterable[Seen], felt: Iterable[Felt] = (),
               dice: random.Random | None = None) -> tuple[float, float] | None:
        """What is seen and felt now; gives the place to press, or nothing."""
        self.look(frame, felt)
        if (wish := self.wish(dice)) is None:
            return None
        x, y = self.lead.place(wish[0].path, self.body.delay)
        self.throw(*wish, x, y)
        return x, y

    def look(self, frame: Iterable[Seen], felt: Iterable[Felt] = ()) -> None:
        """Take in what is seen and felt."""
        self.now += 1
        changed = self._see(frame)
        for one in felt:
            self._feel(one, changed)
        for thing in changed if self.learning else ():
            # nothing was felt: what it was let be for is what it is now, or nothing if it is gone
            if thing.chain:
                self._wonder(thing.chain[-1][1][0], "let be", 0)
            self._hand_back(thing, 0.0 if thing.out else self._best(self._state(thing)))

    def wish(self, dice: random.Random | None = None) -> tuple[_Thing, tuple[str, str]] | None:
        """The thing it would press now, and how it looks to it; the others are let be."""
        busy = {id(o.thing) for o in self.orders}
        best = None
        for thing in self.things:
            if thing.out or id(thing) in busy:
                continue
            state = self._state(thing)
            if thing.drawn[:1] != (state,):
                thing.drawn = state, self.habits.hope(*state, "press", dice)
            sure = thing.drawn[1] * self._aim(thing)
            gain = 2 * sure - 1 - self._worth(state)
            if gain > 0 and (best is None or gain > best[0]):
                best = gain, thing, state
            thing.chain.append((self.now, state))
        if best is None:
            return None
        _, thing, state = best
        thing.chain.pop()
        return thing, state

    def throw(self, thing: _Thing, state: tuple[str, str], x: float, y: float) -> None:
        """A press is on its way: it will land by itself."""
        sure = self.habits.hope(*state, "press") * self._aim(thing)
        self.orders.append(Order(self.now, x, y, thing, state, sure))

    def _aim(self, thing: _Thing) -> float:
        """How likely a press on it lands near enough, by how the last such guesses would have."""
        ahead, path = self.body.delay, thing.path
        offs = []
        for back in (0, 1, 2):
            at = len(path) - 1 - ahead - back
            if ahead and at >= 1:
                x, y = self.lead.place(list(path)[:at + 1], ahead)
                a, b = path[at + ahead]
                offs.append(math.hypot((x - a) / thing.size[0], (y - b) / thing.size[1]))
        return self.body.reach(sum(offs) / len(offs)) if offs else 1.0

    def _worth(self, state: tuple[str, str]) -> float:
        """What letting it be is worth here: what came of it before."""
        worth, times = self.waits.get(" ".join(state), (0.0, 0.0))
        wide, often = self.waits.get(state[0], (0.0, 0.0))
        wide = wide * often / (often + 1)
        return (worth * times + wide) / (times + 1)

    # -- learning ---------------------------------------------------------------------------------
    def _feel(self, felt: Felt, changed: list[_Thing]) -> None:
        if felt.landed and self.orders:
            order = self.orders.popleft()
            if self.learning:
                self.body.landed(self.now - order.at)
                self._pressed(order, felt.good)
            return
        if felt.good is None or not self.learning:
            return
        for thing in changed or self.things:  # something was let be, and that was good or bad
            if thing.chain:
                self._wonder(thing.chain[-1][1][0], "let be", 1 if felt.good else -1)
            self._hand_back(thing, 1.0 if felt.good else -1.0)

    def _pressed(self, order: Order, good: bool | None) -> None:
        thing = order.thing
        if good is None:
            return
        x, y = thing.path[-1]
        off = math.hypot((x - order.x) / thing.size[0], (y - order.y) / thing.size[1])
        right, near = self.habits.hope(*order.state, "press"), self.body.reach(off)
        whole = max(1 - right * near, 1e-6)
        # a plus speaks for both the choice and the aim, a minus is split by which was likelier
        self.habits.learn(*order.state, "press", good, 1.0 if good else (1 - right) / whole)
        self._wonder(order.state[0], "press", 1 if good else -1, 1.0 if good else near)
        if not thing.out:
            self.body.learn(off, good, 1.0 if good else right * (1 - near) / whole)
        # looking on is not to blame for a bad press after it: one could have looked on still
        self._hand_back(thing, 1.0 if good else self._best(order.state))

    def _wonder(self, look: str, deed: str, came: int, share: float = 1.0) -> None:
        """Whether what came of it is like what came before. When it goes on being odd, more
        likely by far of a world that changed than of the one known, old tries at this kind count
        for little and it is learned anew."""
        past = self.past.setdefault((look, deed), [0.0, 0.0, 0.0])
        chance = (past[came + 1] + 0.5) / (sum(past) + 1.5)
        self.odd[look] = max(0.0, self.odd.get(look, 0.0) + share * math.log(1 / 3 / chance))
        keep = min(1.0, 40.0 / (sum(past) + 1e-9))
        past[:] = [n * keep for n in past]
        past[came + 1] += share
        if self.odd[look] < ODD:
            return
        self.odd[look] = 0.0
        for (name, _), pair in self.habits.nodes.items():
            if name.split(" ")[0] == look:
                pair[:] = [n * FADED for n in pair]
        for name, pair in self.waits.items():
            if name.split(" ")[0] == look:
                pair[1] *= FADED
        for (name, _), counts in self.past.items():
            if name == look:
                counts[:] = [n * FADED for n in counts]

    def _best(self, state: tuple[str, str]) -> float:
        """What a thing in this state is worth, when the better of the two is done with it."""
        return max(2 * self.habits.hope(*state, "press") - 1, self._worth(state))

    def _hand_back(self, thing: _Thing, worth: float) -> None:
        """What came of it goes back along what was seen before, the nearest most."""
        for at, state in thing.chain:
            value = worth * PATIENCE ** (self.now - at)
            for name in (" ".join(state), state[0]):
                pair = self.waits.setdefault(name, [0.0, 0.0])
                pair[1] = min(pair[1] + 1, 40.0)
                pair[0] += (value - pair[0]) / pair[1]
        thing.chain = []

    # -- kept between lives -----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "lead": [[*k, v] for k, v in self.lead.sums.items()], "kinds": self.kinds,
            "late": list(self.body.late.items()), "near": list(self.body.near.items()),
            "habits": self.habits.to_dict(), "waits": self.waits,
            "past": [[*k, v] for k, v in self.past.items()]}))

    @classmethod
    def load(cls, path: Path) -> Reflex:
        kept = json.loads(path.read_text())
        return cls(Lead({(a, n): rows for a, n, rows in kept["lead"]}),
                   Body(dict(kept["late"]), dict(kept["near"])),
                   Habits.from_dict(kept["habits"]), [tuple(k) for k in kept["kinds"]],
                   kept["waits"], {(a, b): n for a, b, n in kept["past"]})
