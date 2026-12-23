"""Driving a pointer: a movement is thrown whole, and gets more exact with every repeat.

The hand gives pushes (two numbers a moment, no larger than it can) and sees what they do.  How far
a push carries, which way, how soon, and whether a quick one carries further than a slow one, it is
not told: while it does not know, it pushes at random and looks.  All it goes by is how things
stand to the pointer, so it is one to it whether the pointer runs over a still window or stays in
the middle while all the rest turns.

Given: what a push does is a sum of a plain part and one that grows with its size, weighed by least
squares; a movement is not steered, and is mended only when it has landed.
"""

from __future__ import annotations

import json
import math
import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from debilgi.play.chain import Chain
from debilgi.play.reflex import Felt, Reflex, _solved
from debilgi.play.sight import Seen

LATEST = 16  # a push that shows later than this is not looked for
KEPT = 0.995  # what one push is worth after the next one was seen
SEEN = 12  # pushes seen at work before it trusts what it found
KNOWN = 0.2  # so much of what it sees may be left unexplained by its pushes
LOOK = 4  # moments it looks how a thing moves, when it does not trust its hand
LONGEST = 40  # moments one throw may take
NEARER = 0.6  # a throw that leaves more of the way than this did not bring it nearer
SURE = 0.6  # a press less likely than this to be near enough waits for a mending move


@dataclass(slots=True)
class Hand:
    """What a push does to how things stand to the pointer."""

    cap: float
    sums: dict[int, list[list[list[float]]]] = field(default_factory=dict)  # by lateness, by axis
    fits: dict[int, list[list[float]]] = field(default_factory=dict)
    left: dict[int, float] = field(default_factory=dict)  # by lateness: what was not explained
    held: dict[int, tuple[bool, bool]] = field(default_factory=dict)  # by axis: nothing moved
    often: tuple[float, float] = (0.0, 0.0)  # by axis: how much things shift when it pushes
    whole: float = 0.0  # what there was to explain
    seen: int = 0  # how many pushes were seen at work
    calm: float = 0.0  # how much things tremble with no push at all
    known: bool = False  # once it is, every throw mends it
    late: int = 1  # moments from a push to what it does
    sent: deque = field(default_factory=lambda: deque([(0.0, 0.0)] * (LATEST + 2),
                                                      maxlen=LATEST + 2))

    def _parts(self, push: tuple[float, float]) -> list[float]:
        x, y = push[0] / self.cap, push[1] / self.cap
        size = math.hypot(x, y)
        return [x, y, x * size, y * size]


    def learn(self, bends: Iterable[tuple[float, float]]) -> None:
        """``bends``: how much more each thing shifted against the pointer this moment than the
        one before; a thing that goes evenly by itself adds nothing to it."""
        sent = list(self.sent)
        bends = list(bends)
        if not bends:
            return
        mean = [sum(b[axis] for b in bends) / len(bends) for axis in (0, 1)]
        whole = sum(m * m for m in mean)
        if not any(any(p) for p in sent):
            self.calm += (whole - self.calm) * 0.1 if self.calm else whole
            return
        told = False
        self.often = tuple(o + (abs(m) - o) * 0.1 for o, m in zip(self.often, mean, strict=True))
        for late in range(1, LATEST + 1):
            now, before = self._parts(sent[-late]), self._parts(sent[-late - 1])
            row = [a - b for a, b in zip(now, before, strict=True)]
            guess = self._did(late, row)
            off = sum((m - g) ** 2 for m, g in zip(mean, guess, strict=True))
            self.left[late] = self.left.get(late, 0.0) * 0.95 + off
            if not any(row):
                continue
            # a push that did nothing met an edge, and so tells nothing; nor does the next one,
            # that is measured against it
            stuck = tuple(abs(m) < min(3 * math.sqrt(self.calm), 0.3 * often) for m, often in zip(
                mean, self.often, strict=True))
            held = self.held.get(late, (False, False))
            self.held[late] = stuck
            told = told or not any(stuck)
            self._add(late, row, mean, skip=tuple(a or b for a, b in zip(
                stuck, held, strict=True)))
        self.whole = self.whole * 0.95 + whole
        self.seen += told
        best = min(self.left, key=self.left.get)
        # once it is known, one odd moment does not make it think otherwise
        if not self.known or 2 * self.left[best] < self.left[self.late]:
            self.late = best
        # (0.95 over and over adds up to twenty moments of trembling)
        still = 20 * self.calm
        self.known = self.known or self.seen >= SEEN and self.whole > still and (
            self.left[self.late] - still <= KNOWN * (self.whole - still))

    def _add(self, late: int, row: list[float], did: Iterable[float], weight: float = 1.0,
             skip: tuple[bool, bool] = (False, False)) -> None:
        sums = self.sums.setdefault(late, [
            [[1e-3 * (i == j) for j in range(5)] for i in range(4)] for _ in (0, 1)])
        for rows, came, no in zip(sums, did, skip, strict=True):
            if no:
                continue
            for i in range(4):
                for j in range(4):
                    rows[i][j] = rows[i][j] * KEPT + row[i] * row[j] * weight
                rows[i][4] = rows[i][4] * KEPT + row[i] * came * weight
        self.fits.pop(late, None)

    def learn_throw(self, pushes: list[tuple[float, float]], did: tuple[float, float],
                    weight: float) -> None:
        """What a whole throw did, seen when it is over: it says more than any push of it."""
        self._add(self.late, [sum(row) for row in zip(*map(self._parts, pushes), strict=True)],
                  did, weight)

    def forget(self) -> None:
        """The mouse goes otherwise than it did: it is found out from the start."""
        self.sums, self.fits, self.left, self.often = {}, {}, {}, (0.0, 0.0)
        self.whole, self.seen, self.known, self.late = 0.0, 0, False, 1

    def to_dict(self) -> dict:
        return {"cap": self.cap, "sums": list(self.sums.items()), "left": list(self.left.items()),
                "whole": self.whole, "seen": self.seen, "calm": self.calm, "known": self.known,
                "late": self.late, "often": list(self.often)}

    @classmethod
    def from_dict(cls, kept: dict) -> Hand:
        return cls(kept["cap"], dict(kept["sums"]), left=dict(kept["left"]), whole=kept["whole"],
                   seen=kept["seen"], calm=kept["calm"], known=kept["known"], late=kept["late"],
                   often=tuple(kept["often"]))

    def _did(self, late: int, row: list[float]) -> tuple[float, float]:
        if late not in self.sums:
            return 0.0, 0.0
        if late not in self.fits:
            self.fits[late] = [_solved(rows) for rows in self.sums[late]]
        return tuple(sum(w * r for w, r in zip(fit, row, strict=True)) for fit in self.fits[late])

    def does(self, push: tuple[float, float]) -> tuple[float, float]:
        """How far things will shift against the pointer by this push."""
        return self._did(self.late, self._parts(push))

    def landing(self) -> tuple[float, float]:
        """What the push that lands now does."""
        return self.does(self.sent[-self.late])

    def coming(self) -> tuple[float, float]:
        """What the pushes on their way will do."""
        late = self.late
        ways = [self.does(p) for p in list(self.sent)[len(self.sent) - late + 1:]]
        return sum(w[0] for w in ways), sum(w[1] for w in ways)

    def _push_for(self, x: float, y: float) -> tuple[float, float] | None:
        """The push that shifts things so far, or the largest one that way."""
        self.does((0.0, 0.0))
        if (fit := self.fits.get(self.late)) is None:
            return None
        size = 0.5
        for _ in range(8):
            a, b = fit[0][0] + fit[0][2] * size, fit[0][1] + fit[0][3] * size
            c, d = fit[1][0] + fit[1][2] * size, fit[1][1] + fit[1][3] * size
            if abs(whole := a * d - b * c) < 1e-12:
                return None
            u, v = (d * x - b * y) / whole, (a * y - c * x) / whole
            size = min(1.0, math.hypot(u, v))
        by = self.cap * min(1.0, 1.0 / max(math.hypot(u, v), 1e-9))
        return u * by, v * by

    def throw(self, x: float, y: float, own: tuple[float, float] = (0.0, 0.0),
              ) -> list[tuple[float, float]]:
        """The pushes that bring a thing standing so far off to the pointer; it goes by itself
        ``own`` a moment."""
        pushes = []
        while len(pushes) < LONGEST:
            if (push := self._push_for(-x, -y)) is None:
                return pushes
            pushes.append(push)
            did = self.does(push)
            x, y = x + did[0], y + did[1]
            if math.hypot(*push) < self.cap * 0.999:
                break
            x, y = x + own[0], y + own[1]
        return pushes


@dataclass(slots=True)
class Driver:
    """The same quickness, with a hand that has to get there first."""

    hand: Hand
    reflex: Reflex = field(default_factory=Reflex)
    gone: tuple[float, float] = (0.0, 0.0)  # how far its own pushes have carried it
    offs: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    queue: deque = field(default_factory=deque)
    goal: tuple | None = None
    press: bool = False
    miss: float = 1.0  # how far off a throw ends, in shares of its length
    usual: float = 1.0  # the same without the odd ones
    was: tuple[float, float] = (0.0, 0.0)  # where it stood when the throw began
    meant: tuple[float, float] | None = None  # where the thing is to be when the throw has landed
    thrown: tuple | None = None  # (when it lands, how long it was, its pushes, from where)
    odd: int = 0  # throws one after another that ended far from where they were to
    now: int = 0
    rest: int = 0  # till then the pushes of a throw that was given up are on their way
    log: list = field(default_factory=list)  # of each throw: how far off it ended, in sizes

    def begin(self) -> None:
        self.reflex.begin()
        if isinstance(self.reflex, Chain):
            self.reflex.down = False
        self.rest = 0
        self.gone, self.queue, self.goal, self.thrown = (0.0, 0.0), deque(), None, None
        self.hand.sent.extend([(0.0, 0.0)] * (LATEST + 2))
        self.before = []

    before: list = field(default_factory=list)  # how things stood to the pointer, lately

    def save(self, folder: Path) -> None:
        """What it has learnt; another may begin with it, and mends it by its own throws."""
        folder.mkdir(parents=True, exist_ok=True)
        self.reflex.save(folder / "reflex.json")
        (folder / "hand.json").write_text(json.dumps(
            {**self.hand.to_dict(), "miss": self.miss, "usual": self.usual}))

    @classmethod
    def load(cls, folder: Path) -> Driver:
        kept = json.loads((folder / "hand.json").read_text())
        chained = "chain" in json.loads((folder / "reflex.json").read_text())
        mind = Chain if chained else Reflex
        return cls(Hand.from_dict(kept), mind.load(folder / "reflex.json"),
                   miss=kept["miss"], usual=kept["usual"])

    def moment(self, frame: Iterable[Seen], pointer: tuple[float, float],
               felt: Iterable[Felt] = (), dice: random.Random | None = None,
               ) -> tuple[float, float, bool]:
        """What is seen and felt now; gives a push and whether to press."""
        frame, felt, dice = tuple(frame), tuple(felt), dice or random.Random(0)
        self.now += 1
        stand = [(s.x - pointer[0], s.y - pointer[1], s.look, s.size) for s in frame]
        self.hand.learn(self._bends(stand))
        self.before = [*self.before[-1:], stand]
        push, press = (0.0, 0.0), False
        if not self.hand.known:
            self.queue.clear()
            self.goal = self.thrown = None
            self.reflex.orders.clear()
            if self.hand.calm and self.now % 3:  # (first look; then there, back again, a rest)
                push = tuple(dice.uniform(-1, 1) * self.hand.cap for _ in range(2)) if (
                    self.now % 3 == 1) else tuple(-p for p in self.hand.sent[-1])
        else:
            push, press = self._act(frame, pointer, felt, dice)
        self.hand.sent.append(push)
        return *push, press

    def _bends(self, stand) -> list[tuple[float, float]]:
        """For the things that stood there in the last two moments too: how the shift changed."""
        if len(self.before) < 2:
            return []
        out = []
        one, two = self.before
        # what lies under the pointer may go along with it, and tells of the hand only when alone
        apart = [s for s in stand if math.hypot(s[0] / s[3][0], s[1] / s[3][1]) > 1]
        for x, y, look, _ in apart or stand:
            last = _nearest(two, x, y, look)
            first = last and _nearest(one, 2 * last[0] - x, 2 * last[1] - y, look)
            if first:
                out.append((x - 2 * last[0] + first[0], y - 2 * last[1] + first[1]))
        return out

    def _act(self, frame, pointer, felt, dice) -> tuple[tuple[float, float], bool]:
        did = self.hand.landing()
        self.gone = self.gone[0] - did[0], self.gone[1] - did[1]
        px, py = self.gone
        if any(f.landed for f in felt) and self.reflex.orders:
            self.reflex.orders[0] = replace(self.reflex.orders[0], x=px, y=py)
        self.reflex.look((replace(s, x=s.x - pointer[0] + px, y=s.y - pointer[1] + py)
                          for s in frame), felt)
        if isinstance(self.reflex, Chain):
            self.reflex.follow(px, py)
            if self.reflex.upset and not self.press:
                self.queue.clear()
                self.goal = self.thrown = None
                self.rest = self.now + self.hand.late
            self.reflex.upset = False
        if self.queue:
            push = self.queue.popleft()
            return push, self._pressed_with(push)
        if self.thrown and self.now >= self.thrown[0]:
            self._landed()
        self.reflex.steady = not any(map(any, self.hand.sent))
        if self.thrown or self.reflex.orders or self.now < self.rest:
            return (0.0, 0.0), False
        if self.goal is None or self.goal[0] not in self.reflex.things or self.goal[0].out:
            self.goal = self.reflex.wish(dice)
        if self.goal is None:
            return (0.0, 0.0), False
        thing, _ = self.goal
        late = self.hand.late
        if self.log and not self.trusted and len(thing.path) < LOOK:
            return (0.0, 0.0), False
        x, y = self.reflex.lead.place(thing.path, late)
        nx, ny = thing.path[-1]
        own = ((x - nx) / late, (y - ny) / late)
        far = math.hypot((x - px) / thing.size[0], (y - py) / thing.size[1])
        if self.goal[1] and self.reflex.body.reach(far) >= SURE and self.miss * far * 2 > far:
            return (0.0, 0.0), self._pressed_with(None)  # it stands on it already
        self.queue.extend(self.hand.throw(x - px, y - py, own))
        self.was = nx, ny
        self.meant = nx + own[0] * (len(self.queue) - 1 + late), ny + own[1] * (
            len(self.queue) - 1 + late)
        if not self.queue:
            return (0.0, 0.0), False
        self.press = self.goal[1] is not None and self.reflex.body.reach(self.miss * far) >= SURE
        self.thrown = self.now + len(self.queue) - 1 + late, far, list(self.queue), (
            nx - px, ny - py)
        push = self.queue.popleft()
        return push, self._pressed_with(push)

    def _pressed_with(self, push) -> bool:
        """The press goes with the last push and lands with it."""
        if self.goal is None or push is not None and (self.queue or not self.press):
            return False
        self.reflex.throw(*self.goal, 0.0, 0.0)  # (where, is known when it lands)
        self.goal = None if push is None else self.goal
        return True

    @property
    def trusted(self) -> bool:
        """Whether its throws end about where they were to."""
        return self.miss < 0.3 and not self.odd

    def _landed(self) -> None:
        """How far off the throw ended is what it learns its own exactness by."""
        (_, far, pushes, stood), self.thrown = self.thrown, None
        if self.goal is None:
            return
        thing = self.goal[0]
        if thing.out > 1 or not thing.path:
            self.goal = None
            return
        x, y = thing.path[-1]
        went = self.meant[0] - self.was[0], self.meant[1] - self.was[1]
        did = x - self.gone[0] - stood[0] - went[0], y - self.gone[1] - stood[1] - went[1]
        by_itself = math.hypot(went[0] / thing.size[0], went[1] / thing.size[1])
        self.hand.learn_throw(pushes, did, 4 / (1 + by_itself))
        if self.meant and len(thing.path) > 1:
            # where it was to be by now and is not: the bot carried itself a little otherwise than
            # it thought, so all it remembers of places is moved by that
            by = x - self.meant[0], y - self.meant[1]
            for one in self.reflex.things:
                last = one.path.pop()
                moved = [(a + by[0], b + by[1]) for a, b in one.path]
                one.path.clear()
                one.path.extend((*moved, last))
            if not self.trusted:  # what it saw while it moved was maybe its own moving
                for one in self.reflex.things:
                    while len(one.path) > 1:
                        one.path.popleft()
        off = math.hypot((x - self.gone[0]) / thing.size[0], (y - self.gone[1]) / thing.size[1])
        self.log.append(off)
        part = off / max(far, 0.5)
        self.odd = self.odd + 1 if part > min(
            NEARER, max(0.25, 4 * self.usual)) else 0
        self.miss += (min(part, 2.0) - self.miss) * 0.2
        if not self.odd:  # what is odd does not make itself usual
            self.usual += (part - self.usual) * 0.2
        if self.odd >= 2:
            self.odd, self.miss, self.usual = 0, 1.0, 1.0
            self.hand.forget()
            self.reflex.begin()  # where things are, it reckoned by a hand it did not know
            self.gone, self.goal = (0.0, 0.0), None
            return
        if self.press or thing.out or self.goal[1] is None:
            self.goal = None


def _nearest(stand, x: float, y: float, look) -> tuple | None:
    """What stood nearest to there and looks alike."""
    alike = [s for s in stand if math.dist(s[2], look) < 0.15]
    best = min(alike, key=lambda s: math.hypot(s[0] - x, s[1] - y), default=None)
    return best if best and math.hypot(best[0] - x, best[1] - y) < 0.25 else None
