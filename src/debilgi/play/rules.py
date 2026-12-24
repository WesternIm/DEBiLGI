"""What a game is to the mind: rules it can ask, and nothing told about how to win.

Whose turn it is, what may be done, what comes of it and how it ended. A state and a move are only
things that can be told from others (hashable), so no name in them means anything to the mind. A
game that may begin in more ways than one keeps that in ``opens``: it is no part of its rules.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Protocol


class Rules(Protocol):
    players: int

    def start(self) -> Hashable: ...

    def turn(self, state: Hashable) -> int:
        """Who is to move."""

    def moves(self, state: Hashable) -> Sequence[Hashable]:
        """What may be done; nothing once the game has ended."""

    def after(self, state: Hashable, move: Hashable) -> Hashable: ...

    def end(self, state: Hashable) -> tuple[float, ...] | None:
        """What each player got (1 all, 0 nothing), or None while it goes on."""
