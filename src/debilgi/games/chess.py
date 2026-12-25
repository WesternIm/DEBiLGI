"""Chess by its rules alone: how each piece goes, check, mate, and when nobody wins.

Nothing is said of what a piece is worth or where it stands well.
"""

from __future__ import annotations

from typing import NamedTuple

# a board of 8 by 8 inside one of 10 by 12, so that a step off it lands on a place that is no place
_OFF = "#"
_KNIGHT = (-21, -19, -12, -8, 8, 12, 19, 21)
_ROOK, _BISHOP = (-10, -1, 1, 10), (-11, -9, 9, 11)
_LINES = {"r": _ROOK, "b": _BISHOP, "q": _ROOK + _BISHOP}
_ALL = _ROOK + _BISHOP
_CORNERS = {21: "q", 28: "k", 91: "Q", 98: "K"}
_SQUARES = tuple(20 + 10 * y + x + 1 for y in range(8) for x in range(8))
_BY = (("P", "N", "K", "RQ", "BQ"), ("p", "n", "k", "rq", "bq"))
_DRAWN = 100  # so many half moves with nothing taken and no pawn moved, and it is nobody's


class Position(NamedTuple):
    board: str               # capitals are the first player's
    turn: int
    castles: str             # which ways of castling are left, of KQkq
    passed: int              # where a pawn that went two steps may be taken in passing, or 0
    quiet: int               # half moves since something was taken or a pawn moved
    before: tuple[int, ...]  # positions since then, to know one that comes back


def _read(rows: str) -> str:
    board = _OFF * 20
    for row in rows.split("/"):
        board += _OFF + "".join("." * int(c) if c.isdigit() else c for c in row) + _OFF
    return board + _OFF * 20


def position(fen: str) -> Position:
    """A position from how chess players write it down."""
    rows, turn, castles, passed, *rest = fen.split()
    at = 0 if passed == "-" else 21 + "abcdefgh".index(passed[0]) + 10 * (8 - int(passed[1]))
    state = Position(_read(rows), int(turn == "b"), castles.replace("-", ""), at,
                     int(rest[0]) if rest else 0, ())
    if any(state.board.count(king) != 1 for king in "Kk"):
        raise ValueError(f"each side has one king: {fen}")
    if _hit(state.board, state.board.index("kK"[state.turn]), state.turn):
        raise ValueError(f"no such position is: the king could be taken now: {fen}")
    return state


def square(at: int) -> str:
    return "abcdefgh"[at % 10 - 1] + str(10 - at // 10)


class Chess:
    players = 2

    def __init__(self, fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                 ) -> None:
        self.opens = fen

    def start(self) -> Position:
        return position(self.opens)

    def turn(self, state: Position) -> int:
        return state.turn

    def moves(self, state: Position) -> list[tuple[int, int, str]]:
        """Where from, where to, and what a pawn becomes."""
        king = "Kk"[state.turn]
        out = []
        for move in self._reach(state):
            board = self._moved(state, move)
            if not _hit(board, board.index(king), 1 - state.turn):
                out.append(move)
        return out

    def _reach(self, state: Position):
        board, turn = state.board, state.turn
        mine, theirs = (str.isupper, str.islower) if turn == 0 else (str.islower, str.isupper)
        for at in _SQUARES:
            piece = board[at]
            if not mine(piece):
                continue
            kind = piece.lower()
            if kind == "p":
                step, home, last = (-10, 8, 2) if turn == 0 else (10, 3, 9)
                to = at + step
                goes = []
                if board[to] == ".":
                    goes.append(to)
                    if at // 10 == home and board[to + step] == ".":
                        goes.append(to + step)
                goes += [side for side in (to - 1, to + 1)
                         if theirs(board[side]) or side == state.passed]
                for to in goes:
                    if to // 10 == last:
                        yield from ((at, to, one) for one in "qrbn")
                    else:
                        yield at, to, ""
            elif kind in _LINES:
                for step in _LINES[kind]:
                    to = at + step
                    while board[to] == ".":
                        yield at, to, ""
                        to += step
                    if theirs(board[to]):
                        yield at, to, ""
            else:
                for step in _KNIGHT if kind == "n" else _ALL:
                    to = at + step
                    if board[to] == "." or theirs(board[to]):
                        yield at, to, ""
                if kind == "k":
                    yield from self._castling(state, at)

    @staticmethod
    def _castling(state: Position, at: int):
        board, other = state.board, 1 - state.turn
        for way, side, free in (("K", 1, (1, 2)), ("Q", -1, (-1, -2, -3))):
            if (way if state.turn == 0 else way.lower()) in state.castles and all(
                    board[at + step] == "." for step in free) and not any(
                    _hit(board, at + side * step, other) for step in (0, 1)):
                yield at, at + 2 * side, ""

    @staticmethod
    def _moved(state: Position, move) -> str:
        at, to, becomes = move
        board = list(state.board)
        piece = board[at]
        board[at], board[to] = ".", piece
        if becomes:
            board[to] = becomes.upper() if state.turn == 0 else becomes
        if piece in "Pp" and to == state.passed:
            board[to + (10 if state.turn == 0 else -10)] = "."
        elif piece in "Kk" and abs(to - at) == 2:
            corner, beside = (at + 3, at + 1) if to > at else (at - 4, at - 1)
            board[corner], board[beside] = ".", board[corner]
        return "".join(board)

    def after(self, state: Position, move) -> Position:
        at, to, _ = move
        piece = state.board[at]
        board, castles = self._moved(state, move), state.castles
        if castles:
            lost = _CORNERS.get(at, "") + _CORNERS.get(to, "")
            lost += "kq" if at == 25 else "KQ" if at == 95 else ""
            castles = "".join(one for one in castles if one not in lost)
        pawn = piece in "Pp"
        passed = (at + to) // 2 if pawn and abs(to - at) == 20 else 0
        if pawn or state.board[to] != ".":
            return Position(board, 1 - state.turn, castles, passed, 0, ())
        return Position(board, 1 - state.turn, castles, passed, state.quiet + 1,
                        (*state.before, hash((state.board, state.turn, state.castles))))

    def end(self, state: Position):
        if state.quiet >= _DRAWN or (state.quiet >= 4 and state.before.count(
                hash((state.board, state.turn, state.castles))) >= 2):
            if not self._can_move(state) and self._checked(state):
                return (0.0, 1.0) if state.turn == 0 else (1.0, 0.0)
            return 0.5, 0.5
        if self._can_move(state):
            return None if _enough(state.board) else (0.5, 0.5)
        if self._checked(state):
            return (0.0, 1.0) if state.turn == 0 else (1.0, 0.0)
        return 0.5, 0.5

    def spread(self, state: Position) -> str:
        return state.board

    def thing(self, at: int, piece: str) -> tuple:
        """What a piece is: itself, and itself at its place as its owner sees it."""
        kind = piece.lower()
        if not kind.isalpha():
            return ()
        if kind == piece:
            return (1, kind), (1, (kind, 110 - at + 2 * (at % 10)))
        return (0, kind), (0, (kind, at))

    def stands(self, state: Position) -> dict[int, int]:
        return {at: int(piece.islower()) for at, piece in enumerate(state.board)
                if piece.isalpha()}

    def without(self, state: Position, at: int) -> Position | None:
        if state.board[at] in "Kk":
            return None
        # (with a piece gone, the one who has just moved may stand in check: no such position is)
        other = state._replace(board=state.board[:at] + "." + state.board[at + 1:], castles="",
                               passed=0, quiet=0, before=())
        return None if self._checked(other._replace(turn=1 - state.turn)) else other

    def _checked(self, state: Position) -> bool:
        return _hit(state.board, state.board.index("Kk"[state.turn]), 1 - state.turn)

    def _can_move(self, state: Position) -> bool:
        king = "Kk"[state.turn]
        for move in self._reach(state):
            board = self._moved(state, move)
            if not _hit(board, board.index(king), 1 - state.turn):
                return True
        return False


def _hit(board: str, at: int, by: int) -> bool:
    """Whether that player could take what stands there."""
    pawn, knight, king, line, slant = _BY[by]
    ahead = 10 if by == 0 else -10
    if board[at + ahead - 1] == pawn or board[at + ahead + 1] == pawn:
        return True
    for step in _KNIGHT:
        if board[at + step] == knight:
            return True
    for steps, who in ((_ROOK, line), (_BISHOP, slant)):
        for step in steps:
            to = at + step
            if board[to] == king:
                return True
            while board[to] == ".":
                to += step
            if board[to] in who:
                return True
    return False


def _enough(board: str) -> bool:
    """Whether what is left could ever mate."""
    left = [c for c in board if c not in ".#Kk"]
    return len(left) > 1 or bool(left) and left[0] not in "NnBb"
