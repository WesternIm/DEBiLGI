"""Who sits across the board: what they will do next, and how they go about it.

A few plain manners are tried on them, the same in any game: goes anywhere, takes what wins at
once, also sees what the other would win with, thinks ahead, keeps to what they like to do. Each
manner says how likely every move is; the one that foretold their moves better is believed more
(Bayes over types, as in the survey of Albrecht and Stone 2018). People change, so what was seen
long ago fades, and a new manner needs only a few moves to be noticed.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable

from debilgi.play.mind import Mind
from debilgi.play.rules import Rules

MANNERS = ("anywhere", "takes", "guards", "thinks", "likes")
_FADES = 0.9      # how much of what was believed of them is left after each move
_LASTS = 0.96     # what they like to do fades slower: a liking shows only over many moves
_SLIP = 0.05      # anyone goes anywhere now and then
_THOUGHTS = 300   # how long it is imagined they think
_SHARP = 12.0     # how surely one who thinks takes the better move


class Other:
    def __init__(self, mind: Mind | None = None) -> None:
        self.mind = mind or Mind(_THOUGHTS, seed=0)
        self.belief = dict.fromkeys(MANNERS, 1 / len(MANNERS))
        self.liked: Counter = Counter()    # how often a move was made
        self.offered: Counter = Counter()  # and how often it could have been

    @property
    def manner(self) -> str:
        return max(self.belief, key=self.belief.get)

    def expects(self, game: Rules, state: Hashable) -> dict[Hashable, float]:
        """How likely each of their moves is."""
        shares = self._shares(game, state)
        return {move: sum(self.belief[m] * shares[m][move] for m in MANNERS)
                for move in game.moves(state)}

    def saw(self, game: Rules, state: Hashable, move: Hashable) -> float:
        """What they did; how much of a surprise it was, in bits."""
        shares = self._shares(game, state)
        surprise = -math.log2(sum(self.belief[m] * shares[m][move] for m in MANNERS))
        weighed = {m: self.belief[m] ** _FADES * shares[m][move] for m in MANNERS}
        whole = sum(weighed.values())
        self.belief = {m: w / whole for m, w in weighed.items()}
        for count in (self.liked, self.offered):
            for name in count:
                count[name] *= _LASTS
        self.offered.update(game.moves(state))
        self.liked[move] += 1
        return surprise

    def _shares(self, game: Rules, state: Hashable) -> dict[str, dict[Hashable, float]]:
        moves, me = list(game.moves(state)), game.turn(state)
        after = {move: game.after(state, move) for move in moves}
        wins = [m for m in moves if (end := game.end(after[m])) is not None and end[me] >= 1]
        safe = [m for m in moves if not self._gives_away(game, after[m], me)]
        worths = dict(self.mind.think(game, state).others)
        best = max(worths.values())
        weights = {
            "anywhere": dict.fromkeys(moves, 1.0),
            "takes": dict.fromkeys(wins or moves, 1.0),
            "guards": dict.fromkeys(wins or safe or moves, 1.0),
            "thinks": {m: math.exp(_SHARP * (worths[m] - best)) for m in moves},
            # a place is liked when it is taken whenever it is free
            "likes": {m: ((self.liked[m] + 0.1) / (self.offered[m] + 1)) ** 3 for m in moves},
        }
        even = _SLIP / len(moves)
        return {manner: {m: even + (1 - _SLIP) * w.get(m, 0.0) / sum(w.values()) for m in moves}
                for manner, w in weights.items()}

    @staticmethod
    def _gives_away(game: Rules, state: Hashable, me: int) -> bool:
        """After it somebody else wins at once."""
        if game.end(state) is not None:
            return False
        they = game.turn(state)
        return they != me and any(
            (end := game.end(game.after(state, m))) is not None and end[they] >= 1
            for m in game.moves(state))
