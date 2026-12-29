"""Whether a word nobody has listed tells of a doing, by how it ends. ``books/tails.<lang>.json``
counts, over the different words of live text whose kind is known, how many with that ending tell
of a doing (``scripts/offline/learnt/tails.py``). The longest ending met decides."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_BOOKS = Path(__file__).resolve().parents[3] / "books"
LIKELY = 0.7  # (of the words hidden while counting, 95 of 100 said to be doings at this bar were)


@lru_cache(maxsize=1)
def _tails() -> dict:
    try:
        return json.loads((_BOOKS / "tails.ru.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _told(word: str):
    tails = _tails()
    return next(((word[-k:], tails[word[-k:]]) for k in range(min(5, len(word) - 2), 0, -1)
                 if word[-k:] in tails), None)


def doing_share(word: str) -> float | None:
    """What part of the words ending so tell of a doing; ``None`` with no book of endings."""
    told = _told(word.casefold())
    return told[1][0] / told[1][1] if told else None if not _tails() else 0.0


def likely_doing(word: str) -> bool:
    return (doing_share(word) or 0.0) >= LIKELY


def goes_as(word: str) -> str | None:
    """A doing everybody knows that ends the same way: this one changes as it does."""
    told = _told(word.casefold())
    return told[1][2] if told and len(told[1]) > 2 and told[1][2] else None


__all__ = ["LIKELY", "doing_share", "goes_as", "likely_doing"]
