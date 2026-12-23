"""Why a move wins: what on the board it hangs on, told by how things stand to one another.

A win that is certain is taken apart. Each thing on the board is taken away in thought, or given to
the other side, and if the win still holds that thing had no part in it. What is left is the reason:
so many of mine so far apart, this place empty. It is kept as distances from where the move lands
and not as places, so it is known again in another corner and on a larger board. This is learning
by explaining one example and not by counting many (Mitchell and others 1986).

A reason is a guess all the same: it was found in one position. Wherever it is met again it is
checked against how things really turn out there, and one that does not hold is thrown out.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from typing import Protocol

from debilgi.play.rules import Rules

MINE, THEIRS, FREE = "mine", "theirs", "free"
_DOUBT = 0.9      # a reason that held less often than this is thrown out ...
_CHECKED = 5      # ... once it was checked so often

Place = tuple[int, ...]


class Board(Rules, Protocol):
    """A game with places where things stand."""

    def places(self, state: Hashable) -> Mapping[Place, int | None]:
        """Whose thing stands at each place, or None for nobody's."""

    def lay(self, state: Hashable, place: Place, whose: int | None) -> Hashable:
        """The same position with something else at that place."""

    def lands(self, state: Hashable, move: Hashable) -> Place: ...


@dataclass(slots=True)
class Reason:
    stands: tuple[tuple[Place, str], ...]   # how far from where the move lands, and whose
    steps: int                              # in how many own moves all is decided
    wins: bool                              # for the one who moves, or against
    held: int = 0
    met: int = 0

    def chance(self) -> float:
        return (self.held + 1) / (self.met + 1)


def _away(place: Place, far: Place) -> Place:
    return tuple(a + b for a, b in zip(place, far, strict=True))


def _turned(stands: tuple[tuple[Place, str], ...]) -> set[tuple[tuple[Place, str], ...]]:
    """The same turned about and mirrored: the ways along the board in another order or back."""
    wide = len(stands[0][0]) if stands else 0
    return {tuple(sorted((tuple(sign * far[at] for at, sign in zip(order, signs, strict=True)),
                          what) for far, what in stands))
            for order in permutations(range(wide)) for signs in product((1, -1), repeat=wide)}


def decided(game: Board, state: Hashable, move: Hashable, steps: int) -> bool | None:
    """Whether this move wins (or loses) for certain within so many own moves, or None."""
    return _decided(game, game.after(state, move), game.turn(state), steps)


def _decided(game: Board, then: Hashable, me: int, steps: int) -> bool | None:
    if (end := game.end(then)) is not None:
        return True if end[me] >= 1 else False if end[me] <= 0 else None
    if steps <= 1:
        return None
    for reply in game.moves(then):
        after = game.after(then, reply)
        if (end := game.end(after)) is not None:
            if end[me] >= 1:
                continue
            return None
        if game.turn(after) != me or not any(
                decided(game, after, again, steps - 1) for again in game.moves(after)):
            return None
    return True


class Reasons:
    """The reasons found so far in one game."""

    def __init__(self, seed: int | None = None) -> None:
        self.dice = random.Random(seed)
        self.known: dict[tuple, Reason] = {}
        self._by_steps: dict[tuple[int, bool], list[Reason]] = {}
        self._laid: dict[tuple, list] = {}
        self.hunch = Hunch()

    def explain(self, game: Board, state: Hashable, move: Hashable, steps: int) -> Reason | None:
        """Take a decided move apart and keep what it hangs on."""
        me, lands, then = game.turn(state), game.lands(state, move), game.after(state, move)
        verdict = _decided(game, then, me, steps)
        if verdict is None:
            return None
        needed = {}
        places = [(place, whose) for place, whose in game.places(then).items() if place != lands]
        self.dice.shuffle(places)
        # what is theirs last, and it stays where it is: with it gone the win might come of
        # something else, and this one would be left unexplained
        for place, whose in sorted(places, key=lambda one: one[1] not in (me, None)):
            # a thing is taken away; at an empty place one of another's is put
            other = game.lay(then, place, (me + 1) % game.players if whose is None else None)
            if _decided(game, other, me, steps) is verdict:
                then = other if whose in (me, None) else then
            else:
                needed[place] = FREE if whose is None else MINE if whose == me else THEIRS
        stands = tuple(sorted((tuple(a - b for a, b in zip(place, lands, strict=True)), what)
                              for place, what in needed.items()))
        found = self._add(stands, steps, verdict)
        for turned in _turned(stands):  # it may well hold turned about too; that will be seen
            self._add(turned, steps, verdict)
        self._sort()
        return found

    def _add(self, stands, steps: int, wins: bool) -> Reason:
        return self.known.setdefault((stands, steps, wins), Reason(stands, steps, wins))

    def borrow(self, others: Iterable[Reasons]) -> None:
        """What held in other games is guessed to hold in this one, until it is seen not to."""
        for other in others:
            for reason in other.known.values():
                if reason.held:
                    self._add(reason.stands, reason.steps, reason.wins)
            if other.hunch.wrong[0] > self.hunch.wrong[0]:
                self.hunch = copy.deepcopy(other.hunch)
        self._sort()

    def told(self) -> dict:
        """All of it in plain lists, to be written down."""
        return {"known": [[one.stands, one.steps, one.wins, one.held, one.met]
                          for one in self.known.values()],
                "hunch": [[part, *got] for part, got in self.hunch.told.items()],
                "wrong": self.hunch.wrong}

    @classmethod
    def of(cls, told: dict) -> Reasons:
        reasons = cls()
        for stands, steps, wins, held, met in told["known"]:
            at = tuple((tuple(far), what) for far, what in stands)
            reasons.known[at, steps, wins] = Reason(at, steps, wins, held, met)
        reasons.hunch.told = {tuple(part): [often, adds] for part, often, adds in told["hunch"]}
        reasons.hunch.wrong = told["wrong"]
        reasons._sort()
        return reasons

    def _sort(self) -> None:
        self._by_steps, self._laid = {}, {}
        for reason in self.known.values():
            self._by_steps.setdefault((reason.steps, reason.wins), []).append(reason)
        for reasons in self._by_steps.values():
            reasons.sort(key=lambda reason: len(reason.stands))

    def stand(self, places: Mapping[Place, int | None], lands: Place, me: int, steps: int,
              wins: bool) -> Reason | None:
        """A reason why moving there wins (or loses), if one is known."""
        for reason, mine, theirs, free in self._here(places, lands, steps, wins):
            for at in mine:
                if places[at] != me:
                    break
            else:
                if all(places[at] not in (me, None) for at in theirs) and all(
                        places[at] is None for at in free):
                    return reason
        return None

    def _here(self, places: Mapping[Place, int | None], lands: Place, steps: int, wins: bool):
        """The reasons as they lie on this board around that place, worked out once."""
        key = (lands, steps, wins, len(places))
        found = self._laid.get(key)
        if found is None:
            found = self._laid[key] = []
            for reason in self._by_steps.get((steps, wins), ()):
                at = {what: tuple(_away(lands, far) for far, one in reason.stands if one == what)
                      for what in (MINE, THEIRS, FREE)}
                if all(one in places for ones in at.values() for one in ones):
                    found.append((reason, at[MINE], at[THEIRS], at[FREE]))
        return found

    def about(self, places: Mapping[Place, int | None], lands: Place, me: int
              ) -> tuple[bool, bool, bool, list[Hashable], set[Place]]:
        """All at one glance: does moving there win, would it for another, does it lose, how far
        along every reason that goes through that place is, for me and for the others; and the
        places where I would win next, once there."""
        wins = theirs = loses = False
        next_: set[Place] = set()
        parts: list[Hashable] = []
        for reason, cells, other, free in self._around(places, lands):
            if other or free:  # hangs on more than what is mine
                continue
            mine = against = 0
            left = None
            for at in cells:
                whose = places[at]
                if whose is None:
                    left = at
                else:
                    if whose == me:
                        mine += 1
                    else:
                        against += 1
            if mine == len(cells):
                wins, loses = wins or reason.wins, loses or not reason.wins
            elif against == len(cells) and reason.wins:
                theirs = True
            elif reason.wins and mine == len(cells) - 1 and not against:
                next_.add(left)
            parts.append((reason.wins, len(cells), mine if not against else -1,
                          against if not mine else -1))
        return wins, theirs, loses, parts, next_

    def _around(self, places, lands: Place) -> list:
        """The reasons through a place, each set of places once."""
        key = (lands, "around", len(places))
        found = self._laid.get(key)
        if found is None:
            once = {}
            for wins in (True, False):
                for one in self._here(places, lands, 1, wins):
                    once.setdefault((wins, frozenset(one[1]), one[2], one[3]), one)
            found = self._laid[key] = list(once.values())
        return found

    def check(self, game: Board, state: Hashable, move: Hashable, reason: Reason) -> bool:
        """Whether it holds here too; one that keeps failing is thrown out."""
        held = decided(game, state, move, reason.steps) is reason.wins
        reason.met += 1
        reason.held += held
        if reason.met >= _CHECKED and reason.held < _DOUBT * reason.met:
            self.known = {name: one for name, one in self.known.items() if one is not reason}
            self._sort()
        return held

    def learn(self, game: Board, states: Sequence[Hashable], deep: int = 1) -> None:
        """Go over the positions of a game: what was decided there, and why?"""
        for state in states:
            if game.end(state) is not None:
                continue
            me, places = game.turn(state), game.places(state)
            for steps in range(1, deep + 1):
                won = False
                for move in game.moves(state):
                    lands = game.lands(state, move)
                    for wins in (True, False) if steps == 1 else (True,):
                        known = self.stand(places, lands, me, steps, wins)
                        if known is not None:
                            won |= self.check(game, state, move, known) and wins
                            break
                    else:
                        if steps == 1 or decided(game, state, move, steps):
                            found = self.explain(game, state, move, steps)
                            won |= found is not None and found.wins
                if won:
                    break  # what takes longer is no reason where it can be had sooner


class Hunch:
    """How good a move looks before any counting: by how far along the reasons are that go through
    where it lands. It is learned from the mind's own counting, and where counting turned out
    otherwise than it seemed, the hunch is put right by what it was wrong."""

    def __init__(self) -> None:
        self.told: dict[Hashable, list[float]] = {}   # a part -> how often met, what it adds
        self.wrong = [1.0, 0.0625]   # how often tried, and by how much wrong (squared)

    def of(self, parts: Sequence[Hashable]) -> float:
        told = self.told
        return sum(told[part][1] for part in parts if part in told)

    def learn(self, parts: Sequence[Hashable], more: float) -> None:
        if not parts:
            return
        miss = more - self.of(parts)
        self.wrong[0] += 1
        self.wrong[1] += (miss * miss - self.wrong[1]) / min(self.wrong[0], 1000)
        for part in parts:
            got = self.told.setdefault(part, [0.0, 0.0])
            got[0] += 1
            got[1] += miss / len(parts) / math.sqrt(got[0])
