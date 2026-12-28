"""A line read once is not read again in the same turn.

Over one turn a line is read many times: to keep what it tells, to weigh a new word in it, to plan
the reply, to check what is said back. What it says depends on the line, on whose side it is read
from, on the settings, on the words this server has of its own and on what is supposed while
reading; where all of that is the same, so is the reading, and it is taken as it was.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable
from functools import wraps
from threading import Lock

from debilgi.language import reading_budget

_KEPT = 1024


class _Same:
    """What can't be compared is the same only as itself."""

    __slots__ = ("it",)

    def __init__(self, it) -> None:
        self.it = it

    def __hash__(self) -> int:
        return id(self.it)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Same) and self.it is other.it


def _settings() -> frozenset:
    # Fetch a value only after testing its key. Re-read every relevant setting
    # on every lookup, just as before; a changed flag still changes the cache key.
    return frozenset((key, os.environ[key]) for key in os.environ if key.startswith("DEBILGI_"))


def _supposed() -> tuple:
    from debilgi.language import heard_forms, nuances, own_talk, run_together, views
    from debilgi.language import semantic_graph as graph

    # the book of heard forms grows at night, and with it what a form is taken for
    return (own_talk.voice(), _Same(heard_forms.heard()), *(held if isinstance(
        held := var.get(), str | bool | int | tuple | frozenset | None) else _Same(held) for var in (
        own_talk._SERVER, own_talk._TOLD_OF, own_talk._TAKEN, graph.HEARD_ISLANDS, graph._TO_WHOM,
        graph._STRICTLY, graph.NAMES_HERE, graph._MEANING_CANON, nuances.NEAR, views._READING,
        run_together._CHOOSING)))


def read_once(read: Callable) -> Callable:
    kept: OrderedDict = OrderedDict()
    lock = Lock()

    @wraps(read)
    def reading(text, **named):
        reading_budget.check()
        try:
            key = (text, tuple(sorted(named.items())), _supposed(), _settings())
            # The native read has one additional output on an experimental board.
            # A result memoized for another source/observation cannot replay it.
            if (board := reading_budget.current_board()) is not None:
                key += (_Same(board),)
            hash(key)
        except TypeError:
            return read(text, **named)
        with lock:
            if key in kept:
                kept.move_to_end(key)
                return kept[key]
        found = read(text, **named)
        from debilgi.language.semantic_graph import tired

        if tired():
            return found
        with lock:
            kept[key] = found
            while len(kept) > _KEPT:
                kept.popitem(last=False)
        return found

    reading.cache_clear = kept.clear
    return reading


__all__ = ["read_once"]
