"""A mind for games it is told only the rules of.

It thinks as one does over a board: «I go here, then they go there». Three things are given and are
the same for any game: to look at what comes of a move, to play on from there at random and see
how it ends, and to remember how things ended. What a line, a fork or a good corner is, nobody
tells it; what is good is what ends well.

* Where the game may go is a tree. The branch looked at next is one that has ended well for whoever
  moves there, or one hardly looked at yet (UCT, Kocsis and Szepesvari 2006).
* A position whose end is certain is known and not guessed (Winands and others 2008): a move that
  wins at once is worth all, and a position is lost only when every move there is.
* What a position was worth is kept from game to game, so a position met before is no riddle.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import Path

from debilgi.play.rules import Rules

THOUGHTS = 20000    # how many times at most the game is played on in the head for one move
_PAUSE = 500        # after so many it is asked whether more thinking could change the choice
_CLEARLY = 4.0      # one move is clearly better when it is by so many errors of the count
_CURIOUS = 1.0      # how much a branch hardly looked at draws
_TRUST = 500.0      # what is remembered of a position weighs no more than so many new looks


@dataclass(slots=True)
class _Place:
    """A position in the tree: what was seen past it, for each player."""

    turn: int
    ways: list[Hashable]
    seen: float = 0.0
    got: list[float] = field(default_factory=list)
    after: dict[Hashable, Hashable] = field(default_factory=dict)
    certain: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class Thought:
    """The move chosen, what it is expected to bring, and whether that is certain."""

    move: Hashable
    worth: float
    certain: bool
    others: tuple[tuple[Hashable, float], ...] = ()


class Mind:
    def __init__(self, thoughts: int = THOUGHTS, seed: int | None = None) -> None:
        self.thoughts = thoughts
        self.dice = random.Random(seed)
        # a position (as text) -> how often it was met and what each player got from there
        self.memory: dict[str, list[float]] = {}
        # a position (as text) -> how it surely ends, once that was seen to the end
        self.sure: dict[str, tuple[float, ...]] = {}

    # thinking

    def think(self, game: Rules, state: Hashable, thoughts: int | None = None) -> Thought:
        tree: dict[Hashable, _Place] = {}
        root = self._place(game, state, tree)
        if not root.ways:
            raise ValueError("the game has ended")
        root.certain = None  # how it ends may be known, and the move to it is still to be found
        most = thoughts or self.thoughts
        for count in range(most):
            if root.certain is not None or (
                    count and not count % _PAUSE and self._clear(tree, root, most - count)):
                break
            self._look(game, state, tree)
        for at in {state, *root.after.values()}:
            if tree[at].ways:
                self._keep(repr(at), tree[at])
        me = root.turn
        worths = {move: self._worth_of(tree, root, move, me) for move in root.ways}
        looked = {move: tree[root.after[move]].seen if move in root.after else 0.0
                  for move in root.ways}
        sure = {move: tree[root.after[move]].certain is not None if move in root.after else False
                for move in root.ways}
        open_ = [m for m in root.ways if not sure[m]]
        # of moves whose end is not certain, the one looked at most is the one that kept ending
        # well: one seen once and won by luck is no better for it. What is certain is better than
        # that only when it brings more, and worse only when it brings less
        most = max((looked[m] for m in open_), default=0.0)
        choice = [m for m in open_ if looked[m] == most]
        top = max((worths[m] for m in root.ways if sure[m]), default=-1.0)
        if not choice or top >= max(worths[m] for m in choice):
            choice = [m for m in root.ways if sure[m] and worths[m] == top]
        move = self.dice.choice(choice)
        return Thought(move, worths[move], sure[move], tuple(worths.items()))

    @staticmethod
    def _clear(tree, root: _Place, left: int) -> bool:
        """Whether the choice is made: an easy move takes a moment, a hard one all the time."""
        looks = sorted(((tree[at].seen, tree[at].got[root.turn] / tree[at].seen)
                        for at in root.after.values() if tree[at].seen), reverse=True)
        if len(looks) < 2:
            return len(root.ways) == 1
        (first, worth), (second, _) = looks[:2]
        return first - second > left or all(
            worth - other > _CLEARLY * math.sqrt(0.25 / first + 0.25 / seen)
            for seen, other in looks[1:])

    def _place(self, game: Rules, state: Hashable, tree) -> _Place:
        place = tree.get(state)
        if place is None:
            ended = game.end(state)
            ways = [] if ended is not None else list(game.moves(state))
            place = _Place(game.turn(state), ways, got=[0.0] * game.players, certain=ended)
            known = self.memory.get(repr(state)) if ended is None else None
            if ended is None and (sure := self.sure.get(repr(state))) is not None:
                place.certain = sure
            elif known:
                share = min(1.0, _TRUST / known[0])
                place.seen, place.got = known[0] * share, [g * share for g in known[1:]]
            tree[state] = place
        return place

    def _look(self, game: Rules, state: Hashable, tree) -> None:
        """Once down the tree, on to an end, and what came of it back up."""
        path, place = [state], tree[state]
        while place.certain is None:
            new = [m for m in place.ways if m not in place.after]
            move = self.dice.choice(new) if new else self._draws(tree, place)
            if new:
                place.after[move] = game.after(state, move)
            state = place.after[move]
            path.append(state)
            fresh = state not in tree
            place = self._place(game, state, tree)
            if fresh:
                break
        got = place.certain or self._played_on(game, state)
        for at in reversed(path):
            place = tree[at]
            place.seen += 1
            for player, share in enumerate(got):
                place.got[player] += share
            if place.certain is None:
                self._settle(tree, place)

    def _draws(self, tree, place: _Place) -> Hashable:
        me, spread = place.turn, math.log(place.seen + 1)
        best, move = -1.0, None
        for way in place.ways:
            there = tree[place.after[way]]
            if there.certain is not None:
                if there.certain[me] <= 0 and move is not None:
                    continue  # nothing more to learn of a lost way
                pull = there.certain[me]
            else:
                pull = there.got[me] / there.seen + _CURIOUS * math.sqrt(spread / there.seen)
            if pull > best:
                best, move = pull, way
        return move

    def _settle(self, tree, place: _Place) -> None:
        """A position is certain when a move there wins all, or when every move is certain."""
        me, ends = place.turn, []
        for way in place.ways:
            there = tree.get(place.after[way]) if way in place.after else None
            end = there.certain if there is not None else None
            if end is not None and end[me] >= 1:
                place.certain = end
                return
            ends.append(end)
        if all(end is not None for end in ends):
            place.certain = max(ends, key=lambda end: end[me])

    def _played_on(self, game: Rules, state: Hashable) -> tuple[float, ...]:
        while (got := game.end(state)) is None:
            state = game.after(state, self.dice.choice(game.moves(state)))
        return got

    @staticmethod
    def _worth_of(tree, root: _Place, move: Hashable, me: int) -> float:
        there = tree.get(root.after[move]) if move in root.after else None
        if there is None:
            return 0.0
        return there.certain[me] if there.certain is not None else there.got[me] / there.seen

    # remembering

    def _keep(self, name: str, place: _Place) -> None:
        """What was thought through once is not thought through again: how it surely ends, or all
        that was seen past it."""
        if place.certain is not None:
            self.sure[name] = place.certain
            self.memory.pop(name, None)
        elif place.seen > self.memory.get(name, (0.0,))[0]:
            self.memory[name] = [place.seen, *place.got]

    def remember(self, states: list[Hashable], got: tuple[float, ...]) -> None:
        """A game that was played, position by position, and how it ended."""
        for state in states:
            if repr(state) in self.sure:
                continue
            known = self.memory.setdefault(repr(state), [0.0] * (len(got) + 1))
            known[0] += 1
            for player, share in enumerate(got):
                known[player + 1] += share

    def save(self, path: Path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump({"version": 1, "memory": self.memory, "sure": self.sure}, file,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path: Path, **settings) -> Mind:
        mind = cls(**settings)
        with gzip.open(path, "rt", encoding="utf-8") as file:
            kept = json.load(file)
        mind.memory = kept["memory"]
        mind.sure = {at: tuple(end) for at, end in kept["sure"].items()}
        return mind
