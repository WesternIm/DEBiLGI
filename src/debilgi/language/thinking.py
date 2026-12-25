"""How long to think (``DEBILGI_THOUGHT_APPLY``): as long as something new comes of it.

No number of steps is written down anywhere. A line of thought ends by itself, when a step gives
nothing that was not known (so a circle ends it too), or when the question is answered. What is
nearer to the question is thought of first, so an easy one takes no longer than it did.

A server has other people waiting, so a turn has so many seconds (``DEBILGI_THINK_SECONDS``) in
all. That is a guard and no measure of a thought: where it stops one, the agent says that it did
not think it through, which is another thing than not knowing.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

ENV_SECONDS = "DEBILGI_THINK_SECONDS"


@dataclass
class _Turn:
    until: float
    stopped: bool = False


_TURN: ContextVar[_Turn | None] = ContextVar("thinking_turn", default=None)


def seconds() -> float:
    try:
        return float(os.environ.get(ENV_SECONDS, "") or 20.0)
    except ValueError:
        return 20.0


@contextmanager
def of_a_turn(so_long: float | None = None) -> Iterator[_Turn]:
    """What is thought inside is thought for one turn; a turn inside another is part of it."""
    if (turn := _TURN.get()) is not None and so_long is None:
        yield turn
        return
    turn = _Turn(time.monotonic() + (seconds() if so_long is None else so_long))
    token = _TURN.set(turn)
    try:
        yield turn
    finally:
        _TURN.reset(token)


def goes_on() -> bool:
    """Whether there is time for one more step; that there was none is remembered."""
    turn = _TURN.get()
    if turn is None or time.monotonic() < turn.until:
        return True
    turn.stopped = True
    return False


def was_stopped() -> bool:
    return (turn := _TURN.get()) is not None and turn.stopped


def aside(learn: Callable) -> Callable:
    """A lesson is learnt whole and once for all turns, so its time is not taken of this one."""

    @wraps(learn)
    def learning(*args, **named):
        from debilgi.language import reading_budget

        turn, since = _TURN.get(), time.monotonic()
        token = _TURN.set(None)
        try:
            with reading_budget.shared_lesson():
                return learn(*args, **named)
        finally:
            _TURN.reset(token)
            if turn is not None:
                turn.until += time.monotonic() - since

    return learning


__all__ = ["ENV_SECONDS", "aside", "goes_on", "of_a_turn", "seconds", "was_stopped"]
