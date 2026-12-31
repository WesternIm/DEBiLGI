"""What each tie of a line is: who does it, what is done, when, whose.

``held_together`` says that two words go together; here the tie gets its name. The names are those
of the people who took sentences apart, and what tells one from another was learnt from them
(``scripts/offline/learnt/tie_names.py`` → ``tie_names.ru.npz``): each sign of the two words speaks
for every name, and the loudest is taken.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping
from functools import lru_cache

import numpy as np

from debilgi.language import by_places, held_together


@lru_cache(maxsize=1)
def _book() -> tuple[tuple[str, ...], np.ndarray] | None:
    path = by_places._BOOKS / "tie_names.ru.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as told:
        return tuple(map(str, told["names"])), told["weights"]


@lru_cache(maxsize=4096)
def named(text: str) -> tuple[by_places.Line, Mapping[int, tuple[int, str]]]:
    """The line, and each word of it → (the one it goes with, what it is to it)."""
    line, book = by_places.seen(text), _book()
    if book is None:
        return line, {}
    names, worth = book
    look, found = held_together._Seen(line), {}
    for tie in held_together.ties(line):
        signs = np.fromiter((zlib.crc32(sign.encode()) % len(worth) for sign in held_together.signs(
            line, tie.word, tie.goes_with, look)), np.int64)
        found[tie.word] = tie.goes_with, names[int(worth[signs].sum(0, dtype=np.int32).argmax())]
    return line, found


__all__ = ["named"]
