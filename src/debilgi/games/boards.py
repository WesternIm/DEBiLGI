"""Games with turns, by their rules alone; the mind that plays them knows none of these names."""

from __future__ import annotations

from functools import lru_cache

_WHOSE = {".": None, "x": 0, "o": 1}


class Rows:
    """Marks on a board, so many in a row win: tic-tac-toe, or four in a row where they fall."""

    players = 2

    def __init__(self, wide: int = 3, high: int = 3, row: int = 3, falls: bool = False) -> None:
        self.wide, self.high, self.row, self.falls = wide, high, row, falls
        self.where = tuple((cell % wide, cell // wide) for cell in range(wide * high))
        self.lines = [[] for _ in range(wide * high)]
        for x in range(wide):
            for y in range(high):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    line = [(x + dx * k, y + dy * k) for k in range(row)]
                    if all(0 <= a < wide and 0 <= b < high for a, b in line):
                        cells = tuple(a + b * wide for a, b in line)
                        for cell in cells:
                            self.lines[cell].append(cells)

    def start(self):
        return ("." * (self.wide * self.high), -1, 0)

    def turn(self, state):
        return state[2]

    def moves(self, state):
        board = state[0]
        if self.falls:
            return [x for x in range(self.wide) if board[x] == "."]
        return [i for i, c in enumerate(board) if c == "."]

    def after(self, state, move):
        board, _last, who = state
        cell = self._cell(board, move)
        return (board[:cell] + "xo"[who] + board[cell + 1:], cell, 1 - who)

    def _cell(self, board, move):
        if not self.falls:
            return move
        while move + self.wide < len(board) and board[move + self.wide] == ".":
            move += self.wide
        return move

    def end(self, state):
        board, last, _who = state
        if last < 0:
            return None
        mark = board[last]
        for line in self.lines[last]:
            if all(board[cell] == mark for cell in line):
                return (1.0, 0.0) if mark == "x" else (0.0, 1.0)
        return (0.5, 0.5) if "." not in board else None

    # what stands where, for one who looks at the board and not only at the rules

    def places(self, state):
        return dict(zip(self.where, map(_WHOSE.get, state[0]), strict=True))

    def lay(self, state, place, whose):
        cell = place[0] + place[1] * self.wide
        return (state[0][:cell] + (".xo"[whose + 1] if whose is not None else ".")
                + state[0][cell + 1:], *state[1:])

    def lands(self, state, move):
        return self.where[self._cell(state[0], move)]

    def stands(self, state):
        return {place: whose for place, whose in self.places(state).items() if whose is not None}

    def without(self, state, place):
        board, _last, who = self.lay(state, place, None)
        return board, -1, who  # nobody has just moved


class Heaps:
    """Nim: any number from one heap; who takes the last one wins."""

    players = 2

    def __init__(self, *heaps: int) -> None:
        self.heaps = heaps

    def start(self):
        return (self.heaps, 0)

    def turn(self, state):
        return state[1]

    def moves(self, state):
        return [(i, n) for i, heap in enumerate(state[0]) for n in range(1, heap + 1)]

    def after(self, state, move):
        heaps, who = state
        at, taken = move
        return (heaps[:at] + (heaps[at] - taken,) + heaps[at + 1:], 1 - who)

    def end(self, state):
        if any(state[0]):
            return None
        return (0.0, 1.0) if state[1] == 0 else (1.0, 0.0)


class Loses(Rows):
    """The same board, and who makes the row has lost."""

    def end(self, state):
        got = super().end(state)
        return got and (got[1], got[0])


class Fifteen:
    """Numbers from 1 to 9 are taken in turn; three of one's own that make 15 win."""

    players = 2

    def start(self):
        return (frozenset(), frozenset(), 0)

    def turn(self, state):
        return state[2]

    def moves(self, state):
        return [n for n in range(1, 10) if n not in state[0] and n not in state[1]]

    def after(self, state, move):
        mine = [state[0], state[1]]
        mine[state[2]] = mine[state[2]] | {move}
        return (mine[0], mine[1], 1 - state[2])

    def end(self, state):
        for who in (0, 1):
            own = state[who]
            if any(a != b and 15 - a - b in own and 15 - a - b not in (a, b)
                   for a in own for b in own):
                return (1.0, 0.0) if who == 0 else (0.0, 1.0)
        return (0.5, 0.5) if len(state[0]) + len(state[1]) == 9 else None


class Chomp:
    """A bar of chocolate: a bite takes a square and all above and to the right of it; the corner
    is poisoned."""

    players = 2

    def __init__(self, wide: int = 5, high: int = 4) -> None:
        self.columns = (high,) * wide

    def start(self):
        return (self.columns, 0)

    def turn(self, state):
        return state[1]

    def moves(self, state):
        return [(x, y) for x, tall in enumerate(state[0]) for y in range(tall)]

    def after(self, state, move):
        x, y = move
        return (tuple(tall if at < x else min(tall, y) for at, tall in enumerate(state[0])),
                1 - state[1])

    def end(self, state):
        if state[0][0]:
            return None
        return (1.0, 0.0) if state[1] == 0 else (0.0, 1.0)  # who bit the corner has lost


class Exact:
    """A player that looks at every way to the end; only for games small enough."""

    def __init__(self, game, dice) -> None:
        self.game, self.dice = game, dice
        self.worth = lru_cache(maxsize=None)(self._worth)

    def _worth(self, state):
        got = self.game.end(state)
        if got is not None:
            return got
        me = self.game.turn(state)
        return max((self.worth(self.game.after(state, m)) for m in self.game.moves(state)),
                   key=lambda g: g[me])

    def move(self, state):
        me = self.game.turn(state)
        worths = {m: self.worth(self.game.after(state, m))[me] for m in self.game.moves(state)}
        best = max(worths.values())
        return self.dice.choice([m for m, w in worths.items() if w == best])


class Ahead:
    """A player that looks so many moves ahead and otherwise goes anywhere."""

    def __init__(self, game, dice, deep: int) -> None:
        self.game, self.dice, self.deep = game, dice, deep

    def _worth(self, state, me, deep, low, high):
        got = self.game.end(state)
        if got is not None:
            return got[me]
        if not deep:
            return 0.5
        mine = self.game.turn(state) == me
        for move in self.game.moves(state):
            worth = self._worth(self.game.after(state, move), me, deep - 1, low, high)
            if mine:
                low = max(low, worth)
            else:
                high = min(high, worth)
            if low >= high:
                break
        return low if mine else high

    def move(self, state):
        me = self.game.turn(state)
        worths = {m: self._worth(self.game.after(state, m), me, self.deep - 1, 0.0, 1.0)
                  for m in self.game.moves(state)}
        best = max(worths.values())
        return self.dice.choice([m for m, w in worths.items() if w == best])
