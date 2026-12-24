"""Games where all choose at once, or where not everything is shown.

There is no one best move there: whoever always goes the same way is read and beaten, so what is
looked for is how often to go each way. Every player at every sight of the game keeps count of what
each way brought and goes the better ones more often, the more surely the more was seen; how often
each was gone on the whole comes close to what none can take advantage of (smooth fictitious play,
Fudenberg and Levine 1995; in a tree with moves at once, Lisy and others 2013).

There are two ways to come to a choice, and they work together. A feel comes of games played with
itself: which ways went well when this or that was seen. To count is to play on in the head from
here. Counting begins from the feel, and what is found out weighs more the more was looked at.

What is hidden is guessed anew each time from what is seen, and a choice hangs only on what the one
who makes it sees (one tree over sights and not over the cards themselves, Cowling and others 2012).
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import random
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from debilgi.play.mind import named
from debilgi.play.reads import Reads

LOOKS = 1500      # how many times the game is played on in the head for one choice
_FELT = 200.0     # a feel is worth so many looks
_LOOSE = 1.0      # how loosely it chooses while little was seen
_LEAST = 0.01     # and the least difference that is ever minded
_TRIES = 0.15     # how often a way is gone just to see
_HEARD = 30.0     # a part met less often than so much is hardly heard
_PARTS = 60000     # so many parts are kept in mind
_WARMTH = 0.05    # how much better a way must feel to be gone clearly more often
_LONG = 400       # a game that goes on for so many choices is left as nobody's
_RARELY = 0.5     # a way gone less than so much of an even share was only tried


class BlindRules(Protocol):
    players: int

    def start(self, dice: random.Random) -> Hashable: ...

    def choosers(self, state: Hashable) -> Sequence[int]:
        """Who chooses now, all at once; nobody once the game has ended."""

    def moves(self, state: Hashable, who: int) -> Sequence[Hashable]: ...

    def after(self, state: Hashable, chosen: Mapping[int, Hashable], dice: random.Random
              ) -> Hashable:
        """What comes of it; chance may have a hand in it."""

    def end(self, state: Hashable) -> tuple[float, ...] | None: ...

    def seen(self, state: Hashable, who: int) -> Hashable:
        """All that this player knows of the state."""

    def guess(self, seen: Hashable, dice: random.Random) -> Hashable:
        """A state that would look so."""


def _by_feel(feels: Sequence[float]) -> list[float]:
    """How often to go each way when there is nothing but the feel of it."""
    best = max(feels)
    odds = [math.exp((f - best) / _WARMTH) + 0.02 for f in feels]
    whole = sum(odds)
    return [o / whole for o in odds]


class _Sight:
    """What one player learned about choosing at one sight of the game."""

    __slots__ = ("count", "gone", "got", "looked", "ways")

    def __init__(self, ways: Sequence[Hashable], feels: Sequence[float]) -> None:
        self.ways = list(ways)
        # it is begun from what is felt, as if so much had been seen already
        self.looked = [_FELT] * len(self.ways)
        self.got = [_FELT * f for f in feels]
        self.gone = [0.0] * len(self.ways)
        self.count = 1.0 + _FELT * len(self.ways)

    def shares(self) -> list[float]:
        """The more was seen, the less a way that brings less is gone."""
        means = [g / n for g, n in zip(self.got, self.looked, strict=True)]
        best, sharp = max(means), min(math.sqrt(self.count) / _LOOSE, 1 / _LEAST)
        odds = [math.exp((m - best) * sharp) for m in means]
        whole = sum(odds)
        return [o / whole for o in odds]


class Feel:
    """What a choice brought before beside the usual, by the parts of what was seen then.

    A whole sight hardly ever comes twice, its parts do: each says of each way how much better or
    worse than usual it went with it, and is heard as far as it was met often.
    """

    def __init__(self) -> None:
        # a part of what was seen -> a way -> how often it was gone, what more it brought in all,
        # and how that is heard
        self.told: dict[Hashable, dict[Hashable, list[float]]] = {}
        self.usual, self.learned = 0.0, 0   # what any way brings here, and out of how many

    @staticmethod
    def parts(seen: Hashable) -> list[Hashable]:
        return list(enumerate(seen)) if isinstance(seen, tuple) else [(0, seen)]

    def of(self, seen: Hashable, ways: Sequence[Hashable]) -> list[float]:
        told, out = self.told, [0.0] * len(ways)
        for part in self.parts(seen):
            by_way = told.get(part)
            if by_way is not None:
                for at, way in enumerate(ways):
                    if way in by_way:
                        out[at] += by_way[way][2]
        return out

    def learn(self, seen: Hashable, way: Hashable, more: float) -> None:
        # where all goes well, going well is nothing to a way's credit
        self.learned += 1
        self.usual += (more - self.usual) / self.learned
        more -= self.usual
        for part in self.parts(seen):
            got = self.told.setdefault(part, {}).setdefault(way, [0.0, 0.0, 0.0])
            got[0] += 1
            got[1] += more
            got[2] = got[1] / (got[0] + _HEARD)
        if len(self.told) > _PARTS:  # what came up but once or so tells next to nothing
            often = sorted(sum(got[0] for got in ways.values()) for ways in self.told.values())
            least = often[len(often) // 2]
            self.told = {part: ways for part, ways in self.told.items()
                         if sum(got[0] for got in ways.values()) > least}


@dataclass(frozen=True, slots=True)
class Choice:
    move: Hashable
    shares: tuple[tuple[Hashable, float], ...]  # how often it would go each way


class BlindMind:
    def __init__(self, looks: int = LOOKS, seed: int | None = None) -> None:
        self.looks, self.dice = looks, random.Random(seed)
        self.feels: dict[str, Feel] = {}   # by the rules of a game, what is felt in it
        self.feel = Feel()

    def practise(self, game: BlindRules, times: int) -> None:
        """Play with itself by feel alone."""
        self._think_of(game)
        for _ in range(times):
            self._play_on(game, game.start(self.dice), {})

    def _habits(self, reads: Mapping[int, Reads]) -> dict[int, Reads]:
        """Who of the others is taken to go by habit this time: as often as that is believed."""
        return {who: one for who, one in reads.items()
                if self.dice.random() < one.trust()}

    def _think_of(self, game: BlindRules) -> None:
        self.feel = self.feels.setdefault(named(game), Feel())

    def _play_on(self, game: BlindRules, state: Hashable, habits: Mapping[int, Reads]
                 ) -> tuple[float, ...]:
        """To the end by feel alone, those with habits by them. What came of it is learned where
        nobody went by a habit: the feel is for the game and not for one player."""
        dice, went = self.dice, []
        for _ in range(_LONG):
            if (got := game.end(state)) is not None:
                break
            chosen = {}
            for who in game.choosers(state):
                seen, ways = game.seen(state, who), game.moves(state, who)
                odds = (habits[who].expects(seen, ways) if who in habits
                        else _by_feel(self.feel.of(seen, ways)))
                chosen[who] = way = dice.choices(ways, odds)[0]
                went.append((who, seen, way))
            state = game.after(state, chosen, dice)
        else:
            return game.end(state) or (1 / game.players,) * game.players
        if not habits:
            for who, seen, way in went:
                self.feel.learn(seen, way, got[who] - 1 / game.players)
        return got

    def choose(self, game: BlindRules, seen: Hashable, who: int, looks: int | None = None,
               reads: Mapping[int, Reads] | None = None) -> Choice:
        """``reads``: what is made of the others. They are taken to go by it as often as it is
        believed, and otherwise as well as they can, so that a wrong reading costs little
        (Johanson and others 2007)."""
        self._think_of(game)
        others = {at: one for at, one in (reads or {}).items() if at != who}
        sights: dict[Hashable, _Sight] = {}
        for _ in range(looks or self.looks):
            self._look(game, game.guess(seen, self.dice), sights, others)
        sight = sights[who, seen]
        whole = sum(sight.gone)
        shares = [g / whole for g in sight.gone]
        kept = [s if s * len(shares) >= _RARELY else 0.0 for s in shares]
        whole = sum(kept)
        shares = [k / whole for k in kept]
        # a mix is for one who may read it; one who goes by habit is met with what is best
        if others and self.dice.random() < min(one.trust() for one in others.values()):
            means = [got / looked for got, looked in zip(sight.got, sight.looked, strict=True)]
            best = max(means)
            shares = [(mean == best) / means.count(best) for mean in means]
        move = self.dice.choices(sight.ways, shares)[0]
        return Choice(move, tuple(zip(sight.ways, shares, strict=True)))

    def watch(self, game: BlindRules, state: Hashable, who: int, way: Hashable,
              reads: Reads) -> None:
        """What another did, as far as what they had is known (``state`` is a guess of it)."""
        self._think_of(game)
        seen, ways = game.seen(state, who), game.moves(state, who)
        reads.watch(seen, ways, way, _by_feel(self.feel.of(seen, ways)))

    def _sight(self, game: BlindRules, state: Hashable, who: int, seen: Hashable) -> _Sight:
        ways = game.moves(state, who)
        return _Sight(ways, self.feel.of(seen, ways))

    def _look(self, game: BlindRules, state: Hashable, sights, reads) -> None:
        dice, path, fresh, got = self.dice, [], False, None
        habits, been = self._habits(reads), {state}
        while not fresh and game.end(state) is None:
            chosen = {}
            for who in game.choosers(state):
                name = (who, game.seen(state, who))
                if who in habits:
                    ways = game.moves(state, who)
                    chosen[who] = dice.choices(ways, habits[who].expects(name[1], ways))[0]
                    continue
                sight = sights.get(name)
                if sight is None:
                    sight = sights[name] = self._sight(game, state, who, name[1])
                    fresh = True
                shares, known = sight.shares(), sight.count - _FELT * len(sight.ways)
                for at, share in enumerate(shares):
                    sight.gone[at] += share * known
                even = _TRIES / len(shares)
                at = dice.choices(range(len(shares)), [(1 - _TRIES) * s + even for s in shares])[0]
                chosen[who] = sight.ways[at]
                path.append((who, sight, at))
            state = game.after(state, chosen, dice)
            if state in been or len(been) > _LONG:  # it has brought nobody anything so far
                got = (1 / game.players,) * game.players
                break
            been.add(state)
        if got is None:
            got = self._play_on(game, state, habits)
        for who, sight, at in path:
            sight.count += 1
            sight.looked[at] += 1
            sight.got[at] += got[who] - 1 / game.players

    def save(self, path: Path) -> None:
        kept = {name: [[repr(part), [[repr(way), *got[:2]] for way, got in ways.items()]]
                       for part, ways in feel.told.items()] for name, feel in self.feels.items()}
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump({"version": 1, "feels": kept}, file, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path, **settings) -> BlindMind:
        mind = cls(**settings)
        with gzip.open(path, "rt", encoding="utf-8") as file:
            kept = json.load(file)
        for name, parts in kept["feels"].items():
            mind.feels[name] = feel = Feel()
            for part, ways in parts:
                feel.told[ast.literal_eval(part)] = {
                    ast.literal_eval(way): [count, more, more / (count + _HEARD)]
                    for way, count, more in ways}
        return mind
