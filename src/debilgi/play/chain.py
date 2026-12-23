"""Deeds one after another, where only the last is felt: take, bring, let go.

A deed is to go to a thing and turn the button.  What it does is not told.  Of each the bot keeps
what it saw come of it (I see, I do, I expect), and what is worth doing now is reckoned from the
end back along these: so one good end teaches the whole way to it.

Given: what goes along with the pointer while other things stand is «with me».
Learned: whether anything can be taken, by which turns of the button, and what belongs where.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from debilgi.play.reflex import Felt, Reflex, _Thing
from debilgi.play.sight import Seen

OPEN = 0.3  # what a deed never tried may be worth
LATER = 0.9  # what a good end is worth one deed earlier
OLD = 0.7  # what a try is worth after the next one of the same deed
STEADY = 1.6  # tries that came out alike make it sure (three of them do)
GONE = 0.1  # what is left of what was known when it proves otherwise
FAR = 1.2  # the pointer has to go so many sizes to show what goes along

Now = tuple[int, bool]  # the kind of thing with me (or -1), and how the button stands


@dataclass(slots=True)
class Chain(Reflex):
    came: dict[tuple[Now, int], dict] = field(default_factory=dict)  # what came of each deed
    tried: dict[tuple[Now, int], float] = field(default_factory=dict)  # how often it was done
    held: _Thing | None = field(init=False, default=None)
    down: bool = field(init=False, default=False)
    done: tuple | None = field(init=False, default=None)  # a deed whose outcome is not seen yet
    sure: bool = field(init=False, default=False)  # it knows that outcome, and need not try it
    upset: bool = field(init=False, default=False)  # it is otherwise than it was thought
    since: tuple = field(init=False, default=())  # where the pointer and the things then were

    def begin(self) -> None:
        Reflex.begin(self)
        self.held, self.done, self.since, self.upset = None, None, (), False

    # -- what goes along --------------------------------------------------------------------------
    def follow(self, x: float, y: float) -> None:
        """The pointer is here now: does anything go along with it?"""
        here = [t for t in self.things if not t.out]
        if self.held is not None and self.held.out:
            self._with(None)
        if not self.since:
            self.since = x, y, {id(t): t.path[-1] for t in here}
            return
        ox, oy, was = self.since
        went = x - ox, y - oy
        old = [t for t in here if id(t) in was]
        near = [t for t in old if math.hypot((was[id(t)][0] - ox) / t.size[0],
                                             (was[id(t)][1] - oy) / t.size[1]) < 1]
        size = (near or old or [None])[0]
        if size is None or math.hypot(went[0] / size.size[0], went[1] / size.size[1]) < FAR:
            return
        along = {id(t) for t in old if math.dist(
            went, (t.path[-1][0] - was[id(t)][0], t.path[-1][1] - was[id(t)][1])
        ) < 0.4 * math.hypot(*went)}
        self.since = x, y, {id(t): t.path[-1] for t in here}
        if len(along) == len(old):
            return  # all of them go along: it is the pointer that did not go
        self._with(next((t for t in near if id(t) in along), None), seen=True)

    def _with(self, thing: _Thing | None, seen: bool = False) -> None:
        if thing is not self.held:
            self.held, self.upset = thing, True
        if self.done and seen:
            self._know(*self.done, self._now())
            self.done = None

    def _now(self) -> Now:
        return (self.held.kind if self.held else -1), self.down

    # -- what is worth doing ----------------------------------------------------------------------
    def wish(self, dice: random.Random | None = None) -> tuple[_Thing, tuple | None] | None:
        dice = dice or random.Random(0)
        others = [t for t in self.things if not t.out and t is not self.held]
        if not others:
            return None
        if self.done and not self.sure:  # what came of the last deed shows when it moves
            x, y = self.since[:2] if self.since else (0.0, 0.0)
            far = [t for t in others if math.hypot((t.path[-1][0] - x) / t.size[0],
                                                   (t.path[-1][1] - y) / t.size[1]) > FAR + 0.5]
            return (dice.choice(far), None) if far else None
        now, kinds = self._now(), sorted({t.kind for t in self.things if not t.out})
        worth = {k: self._deed(now, k, kinds, 5) for k in {t.kind for t in others}}
        best = max(worth.values())
        thing = dice.choice([t for t in others if worth[t.kind] > best - 1e-6])
        return thing, (now, thing.kind)

    def _deed(self, now: Now, kind: int, kinds: list[int], deep: int) -> float:
        if not (came := self.came.get((now, kind))):
            return OPEN
        good = sum(often * (then if isinstance(then, int) else
                            LATER * self._state_worth(then, kinds, deep - 1))
                   for then, often in came.items()) / sum(came.values())
        # the oftener it was done, the less is left to hope for from it
        return good + (OPEN - good) / (1 + self.tried[now, kind])

    def _state_worth(self, now: Now, kinds: list[int], deep: int) -> float:
        if deep <= 0:
            return 0.0
        return max((self._deed(now, k, kinds, deep) for k in kinds if k != now[0]), default=0.0)

    # -- learning ---------------------------------------------------------------------------------
    def throw(self, thing: _Thing, state: tuple, x: float, y: float) -> None:
        self.orders.append(_Turn(thing, state, self.now))

    def look(self, frame: Iterable[Seen], felt: Iterable[Felt] = ()) -> None:
        self.now += 1
        self._see(frame)
        for one in felt:
            if one.landed and self.orders:
                self._turned(self.orders.popleft(), one.good)
            elif one.landed:  # of a turn it has forgotten
                self.down = not self.down

    def _turned(self, order: _Turn, good: bool | None) -> None:
        self.body.landed(self.now - order.at)
        if self.done:  # it did not go away from there, so that came as it thought
            self._know(*self.done, self._now())
        now, self.down, self.since = self._now(), not self.down, ()
        if good is not None:
            self._know(now, order.state[1], 1 if good else -1)
            self.held, self.done = None, None
            return
        came = self.came.get((now, order.state[1]), {})
        self.done, self.sure = (now, order.state[1]), False
        if len(came) == 1 and sum(came.values()) > STEADY and isinstance(
                then := next(iter(came)), tuple):
            # it knows what comes of this, and sees on its way whether it is so
            mine = [t for t in (self.held, order.thing) if t and t.kind == then[0]]
            self.sure = then[0] == -1 or bool(mine)
            if self.sure:
                self.held = mine[0] if mine else None

    def _know(self, now: Now, kind: int, then) -> None:
        if not self.learning:
            return
        came = self.came.setdefault((now, kind), {})
        if then not in came and sum(came.values()) > STEADY:
            # An end that proves otherwise puts all known ends in doubt. What the hands can do is
            # not doubted for that, nor is a deed that comes out now so, now so, new each time.
            ends = isinstance(then, int) or all(isinstance(one, int) for one in came)
            for deed, known in self.came.items() if ends else ():
                if any(isinstance(one, int) for one in known):
                    self.tried[deed] = GONE
                    for one in known:
                        known[one] *= GONE
        for one in came:
            came[one] *= OLD
        came[then] = came.get(then, 0.0) + 1
        self.tried[now, kind] = self.tried.get((now, kind), 0.0) + 1

    # -- kept between lives -----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        Reflex.save(self, path)
        kept = json.loads(path.read_text())
        kept["chain"] = [[*now, kind, self.tried[now, kind], list(came.items())]
                         for (now, kind), came in self.came.items()]
        path.write_text(json.dumps(kept))

    @classmethod
    def load(cls, path: Path) -> Chain:
        old = Reflex.load(path)
        new = cls(old.lead, old.body, old.habits, old.kinds, old.waits, old.past)
        for held, down, kind, tried, came in json.loads(path.read_text()).get("chain", ()):
            new.tried[(held, down), kind] = tried
            new.came[(held, down), kind] = {
                then if isinstance(then, int) else tuple(then): often for then, often in came}
        return new


@dataclass(frozen=True, slots=True)
class _Turn:
    thing: _Thing
    state: tuple
    at: int
    x: float = 0.0
    y: float = 0.0
