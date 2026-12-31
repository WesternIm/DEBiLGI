"""Where a comma would stand, had it been put (``DEBILGI_THOUGHT_LOOSE``).

Not everybody puts them, and what they part is there all the same. The marks are hints: where people
do put them was counted on live lines by the words round the place (``scripts/offline/learnt/
commas.py`` → ``books/commas.ru.json.gz``). Where a line has none and he is sure, he puts them for
himself while he reads; the line of the one who wrote it is never changed.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from debilgi.language import by_places

_ENDS = re.compile(r"[.!?…]*\s*$")
_MARKED = re.compile(r"[,;:()\[\]\n]|\s[—–-]\s")  # (who puts one puts them where they are due)
_LONG, _MOST = 5, 60


@lru_cache(maxsize=65536)
def _kind(word: str) -> tuple[str, str, tuple[str, ...]]:
    one = by_places.look(word)
    return one.part, one.doing.kind if one.doing else "-", tuple(sorted(one.cases))[:3]


def signs(low: Sequence[str], at: int, last: int) -> list[str]:
    """What stands round the place before ``at``; ``last`` is where the last comma was put."""
    none = ("^", "-", ())
    a, b = _kind(low[at - 1]), _kind(low[at])
    c = _kind(low[at + 1]) if at + 1 < len(low) else none
    z = _kind(low[at - 2]) if at > 1 else none
    left = any(_kind(w)[1] != "-" for w in low[max(last, at - 9):at])
    right = any(_kind(w)[1] != "-" for w in low[at:at + 7])
    does = f"{left:d}{right:d}"
    return [f"b|{low[at]}", f"a|{low[at - 1]}", f"ab|{a[0]}{a[1]}|{b[0]}{b[1]}",
            f"b2|{low[at]}|{c[0]}", f"zab|{z[0]}|{a[0]}|{b[0]}", f"abc|{a[0]}|{b[0]}|{c[0]}{c[1]}",
            f"d|{does}|{b[0]}", f"d2|{does}|{low[at]}",
            f"ca|{a[0]}{b[0]}|{bool(set(a[2]) & set(b[2])):d}",
            f"cs|{'/'.join(a[2])}|{'/'.join(b[2])}|{a[0]}{b[0]}"]


@lru_cache(maxsize=1)
def weights() -> Mapping[str, float]:
    path = Path(__file__).resolve().parents[3] / "books" / "commas.ru.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as book:
        return json.load(book)


def places(low: Sequence[str], sure: float = 0.0) -> Iterator[int]:
    """Before which words a comma would stand."""
    book, last = weights(), 0
    for at in range(1, len(low)):
        if sum(book.get(one, 0.0) for one in signs(low, at, last)) + book.get("", 0.0) > sure:
            last = at
            yield at


def put_back(text: str) -> str:
    """The line with the commas nobody put, or the line as it is."""
    words = text.split()
    if not weights() or not _LONG <= len(words) <= _MOST or _MARKED.search(text):
        return text
    if re.search(r"[.!?…]\s+\S", _ENDS.sub("", text)):
        return text  # (one line at a time)
    low = [w.strip("«»\"“”.!?…").casefold() or w for w in words]
    for at in places(low):
        words[at - 1] += ","
    return " ".join(words)
