"""How well one stands, seen at a glance: by what is on the board, without playing on.

What each kind of thing is worth, and where it stands well, nobody tells. It is learned from games
played with itself, as Samuel's checkers player learned in 1959: what the winners had more of than
the losers. Many games are weighed at once, since one game says next to nothing.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Iterable, Sequence
from operator import getitem
from typing import Protocol

import numpy as np

from debilgi.play.rules import Rules

_APART = 2        # positions so many moves apart are taken from a game
_ROUNDS = 200      # how often all the games are gone over
_FIRM = (1.0, 4.0, 16.0)  # how much must be seen of a thing before it counts: the best is found
_ASIDE = 5        # one game in so many is kept aside to find it by
_LATER = 0.95      # how much of what a position came to is told by the end, from move to move
_STRAY = 0.03     # how often a move is made anyhow in games played with care, so they differ
_OPENED = 12      # and at most how many first moves


class Things(Rules, Protocol):
    def spread(self, state: Hashable) -> Sequence[Hashable]:
        """What is to be seen at each place, always in the same order."""

    def thing(self, at: int, mark: Hashable) -> Iterable[tuple[int, Hashable]]:
        """Whose a thing seen at a place is, and what it is; it may be told in several ways."""


class _At(dict):
    """What a thing at one place adds for the first player, kept once it was asked."""

    def __init__(self, game: Things, at: int, adds: dict[Hashable, float]) -> None:
        self.told = game, at, adds

    def __missing__(self, mark: Hashable) -> float:
        game, at, adds = self.told
        self[mark] = whole = sum(-adds.get(what, 0.0) if whose else adds.get(what, 0.0)
                                 for whose, what in game.thing(at, mark))
        return whole


class Standing:
    def __init__(self, seed: int | None = None) -> None:
        self.dice = random.Random(seed)
        self.adds: dict[Hashable, float] = {}   # what a thing of one's own adds
        self.games: list[tuple[list[dict[Hashable, int]], float]] = []
        self._places: list = []   # what each thing at each place adds, by ``adds``

    def of(self, game: Things, state: Hashable) -> float:
        """How likely the first player is to win, as it looks."""
        spread = game.spread(state)
        if not self._places or self._places[0][0] is not game or (
                self._places[0][1] is not self.adds):
            self._places = [(game, self.adds), [
                _At(game, at, self.adds) for at in range(len(spread))]]
        return _share(sum(map(getitem, self._places[1], spread)))

    def practise(self, game: Things, times: int, care: bool = False) -> None:
        """Play with itself, anyhow or, with care, by what was learned and minding the answer, and
        then think over all that was played."""
        for _ in range(times):
            state, met, seen = game.start(), 0, []
            anyhow = self.dice.randint(2, _OPENED) if care else 0
            while (end := game.end(state)) is None:
                if not care:
                    state = self._goes(game, state)
                elif met < anyhow or self.dice.random() < _STRAY:
                    state = game.after(state, self.dice.choice(game.moves(state)))
                else:
                    state = game.after(state, self.ahead(game, state))
                met += 1
                if met % _APART == 0 and met > anyhow:
                    seen.append(_more(game, state))
            if seen:
                self.games.append((seen, end[0]))
        self.weigh()

    def _goes(self, game: Things, state: Hashable) -> Hashable:
        """Anyhow, but a win that is there is taken."""
        moves = list(game.moves(state))
        self.dice.shuffle(moves)
        for move in moves:
            then = game.after(state, move)
            if (end := game.end(then)) is not None and end[game.turn(state)] >= 1:
                break
        return then

    @classmethod
    def agreed(cls, many: Sequence[Standing]) -> Standing:
        """What several who practised apart come to together: chance led each its own way."""
        found = cls()
        for one in many:
            for what, worth in one.adds.items():
                found.adds[what] = found.adds.get(what, 0.0) + worth / len(many)
        return found

    def ahead(self, game: Things, state: Hashable) -> Hashable:
        """The move after which the best answer leaves one standing best."""
        moves = list(game.moves(state))
        self.dice.shuffle(moves)
        turn, best, chosen = game.turn(state), -1.0, moves[0]
        for move in moves:
            then, worst = game.after(state, move), 2.0
            if (end := game.end(then)) is not None:
                worst = end[turn]
            else:
                for answer in game.moves(then):
                    after = game.after(then, answer)
                    end = game.end(after)
                    look = end[0] if end is not None else self.of(game, after)
                    worst = min(worst, 1 - look if turn else look)
                    if worst <= best:
                        break
            if worst > best:
                best, chosen = worst, move
        return chosen

    def weigh(self) -> None:
        """What each thing must be worth for the games to have ended as they did. A game is one
        witness, however long it went on: its positions are much the same one over and over, and
        taken each for its own they would swear to whatever happened to stand there."""
        if not self.games:
            return
        kept = [i % _ASIDE == 0 for i in range(len(self.games))]
        games = _Games(self.games)
        aside = np.array(kept)[games.of]
        firm = max(_FIRM, key=lambda firm: games.told(games.fit(firm, ~aside), aside)) if (
            len(self.games) > 4 * _ASIDE) else _FIRM[-1]
        self.adds = dict(zip(games.things, games.fit(firm).tolist(), strict=True))


class _Games:
    """Games as one table: which thing there was more of, in which position of which game."""

    def __init__(self, games) -> None:
        at: dict[Hashable, int] = {}
        seen = [(i, more) for i, (positions, _) in enumerate(games) for more in positions]
        self.of = np.array([i for i, _ in seen])
        self.got = np.array([games[i][1] for i, _ in seen], float)
        self.weight = np.array([1 / len(games[i][0]) for i, _ in seen])
        # the same, a game to a line, put to the right: where it ended is the last place of all
        long = np.array([len(positions) for positions, _ in games])
        self.ends = np.array([end for _, end in games], float)
        self.line = np.full((len(games), long.max()), -1)
        self.line[np.arange(long.max()) >= (long.max() - long)[:, None]] = np.arange(len(seen))
        self.row = np.repeat(np.arange(len(seen)), [len(more) for _, more in seen])
        self.column = np.array([at.setdefault(what, len(at)) for _, more in seen for what in more])
        self.many = np.array([n for _, more in seen for n in more.values()], float)
        self.things = list(at)
        # things stand together, and a step made for all of them at once is made with care
        self.whole = np.bincount(self.row, np.abs(self.many), len(seen))

    def looks(self, adds) -> np.ndarray:
        whole = np.bincount(self.row, self.many * adds[self.column], len(self.of))
        return 1 / (1 + np.exp(-np.clip(whole, -50, 50)))

    def later(self, look: np.ndarray) -> np.ndarray:
        """What each position came to: mostly how the game ended, and a little how it stood on
        the way there, so that a game lost by one late mistake does not blame its beginning."""
        came, then = np.empty(len(look)), self.ends.copy()
        for at in range(self.line.shape[1] - 1, -1, -1):
            here = self.line[:, at]
            is_ = here >= 0
            came[here[is_]] = then[is_]
            then[is_] = _LATER * then[is_] + (1 - _LATER) * look[here[is_]]
        return came

    def fit(self, firm: float, only=None) -> np.ndarray:
        adds, weight = np.zeros(len(self.things)), self.weight if only is None else (
            self.weight * only)
        for _ in range(_ROUNDS):
            look = self.looks(adds)
            miss = (self.later(look) - look) * weight
            open_ = look * (1 - look) * weight * self.whole
            pull = np.bincount(self.column, miss[self.row] * self.many, len(adds))
            hold = np.bincount(self.column, open_[self.row] * self.many ** 2, len(adds))
            adds += (pull - firm * adds) / (firm + hold)
        return adds

    def told(self, adds, only) -> float:
        """How well what was learned from the others tells these."""
        look = np.clip(self.looks(adds), 1e-9, 1 - 1e-9)
        return float(np.sum(self.weight[only] * (
            self.got * np.log(look) + (1 - self.got) * np.log(1 - look))[only]))


def _more(game: Things, state: Hashable) -> dict[Hashable, int]:
    """How many more of each thing the first player has."""
    more: dict[Hashable, int] = {}
    for at, mark in enumerate(game.spread(state)):
        for whose, what in game.thing(at, mark):
            more[what] = more.get(what, 0) + (-1 if whose else 1)
    return {what: many for what, many in more.items() if many}


def _share(whole: float) -> float:
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, whole))))
