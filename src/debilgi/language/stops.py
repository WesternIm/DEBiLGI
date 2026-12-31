"""Where one sentence ends and the next begins, though nobody put the full stop
(``DEBILGI_THOUGHT_LOOSE``).

The words round a place only hint at it: how much each hint weighs was counted on live neighbours
run together (``scripts/offline/learnt/stops.py`` → ``books/stops.ru.json.gz``). The judge is the
reading itself. A line whose words are left over is read again, parted at the likeliest places; it
stays parted only where both halves are whole thoughts and take in clearly more of it. The line of
the one who wrote it is never changed.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from debilgi.language import commas

_LEAST, _MOST = 7, 45                     # words in a line
_TRIED, _MORE = 4, 4                      # places tried; words more it has to take in
_HINT, _SURE = 0.25, 4.0
_INNER = re.compile(r"[.!?…]\s+\S|[\n()\[\]«»\"]")
_BARE = re.compile(r"[^\w-]")


def _side(kinds: Sequence[tuple]) -> str:
    does = min(2, sum(part == "verb" and doing != "-" for part, doing, _ in kinds))
    return f"{does}{any('nominative' in cases for *_, cases in kinds):d}"


def signs(low: Sequence[str], at: int) -> list[str]:
    """What stands round the place before ``at``, and what each side has."""
    kinds = [commas._kind(w) for w in low]
    a, b = kinds[at - 1], kinds[at]
    c = kinds[at + 1] if at + 1 < len(low) else ("^", "-", ())
    left, right = _side(kinds[:at]), _side(kinds[at:])
    doer = f"{b[0]}{'nominative' in b[2]:d}"
    return [*commas.signs(low, at, 0), f"LR|{left}|{right}", f"LRb|{left}|{right}|{b[0]}{b[1]}",
            f"LRw|{left}|{right}|{low[at]}", f"nb|{doer}|{c[0]}{c[1]}|{right}",
            f"len|{min(at, 8)}|{min(len(low) - at, 8)}",
            f"na|{a[0]}|{'/'.join(a[2])}|{doer}|{left}|{right}"]


@lru_cache(maxsize=1)
def weights() -> Mapping[str, float]:
    path = Path(__file__).resolve().parents[3] / "books" / "stops.ru.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as book:
        return json.load(book)


def places(low: Sequence[str]) -> list[tuple[float, int]]:
    """The likeliest places for a full stop: how likely, before which word."""
    book = weights()
    told = [(sum(book.get(one, 0.0) for one in signs(low, at)), at)
            for at in range(2, len(low) - 1)]
    return [one for one in sorted(told, reverse=True)[:_TRIED] if one[0] > 0]


def _taken(thoughts) -> set[str]:
    """The words of a line that have found a place in its thoughts."""
    return {t.predicate.lemma for t in thoughts} | {
        getattr(d.argument.head, "lemma", "") for t in thoughts for d in t.dependencies
        if d.role != "unread"}


def _whole(thoughts) -> bool:
    # (what hangs on another piece, «если дождь, …», is no thought by itself)
    roles = {d.role for t in thoughts for d in t.dependencies}
    return "subject" in roles and "condition" not in roles


def parted(text: str, thoughts, read: Callable) -> str | None:
    """The line with the full stop nobody put, or nothing where it is as well read without."""
    words = text.rstrip(" .!?…").split()
    if not _LEAST <= len(words) <= _MOST or not weights() or _INNER.search(text.rstrip(" .!?…")):
        return None
    low = [(_BARE.sub("", w) or "и").casefold() for w in words]
    heavy = sum(commas._kind(w)[0] not in {"preposition", "conjunction", "particle"} for w in low)
    known = len(_taken(thoughts))
    if heavy - known < _MORE or sum(commas._kind(w)[1] != "-" for w in low) < 2:
        return None  # (nothing is left over)
    best, most = None, float(known + _MORE)
    for worth, at in places(low):
        if words[at - 1].endswith(","):
            continue  # (who put a comma there forgot no full stop)
        first, second = " ".join(words[:at]).rstrip(",") + ".", " ".join(words[at:])
        one = read(first)
        two = read(second + ".") if _whole(one) else ()
        if not _whole(two):
            continue
        # (``worth`` counts from a place as likely as any; a sure one is about 4 above that)
        share = len(_taken(one)) + len(_taken(two)) + _HINT * (worth - _SURE)
        if share > most:
            best, most = f"{first} {second[0].upper()}{second[1:]}", share
    return best and best + (re.search(r"[.!?…]*\s*$", text)[0].strip() or ".")
