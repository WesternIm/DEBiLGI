"""What a copied page has between the lines of a sentence and is no part of it: the head of the
page, its number, what is written under a picture (``DEBILGI_THOUGHT_LOOSE``).

No list of heads or of short words («рис.»). A sentence that was not closed goes on with a small
letter; what stands before that and is closed itself cannot be what goes on, so it came between.
What says something of its own is kept, after the sentence it tore.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

_NUMBER = re.compile(r"\W*\d{1,4}\W*")
_CLOSED = re.compile(r"[.!?…:;][»\")]*$")
_GOES_ON = re.compile(r"[а-яёa-z]")
_BETWEEN, _AGAIN = 6, 3                   # lines that may come between; times a head comes
_SAYS = 3                                 # words of a line that is a piece of a sentence
_OPEN, _ROOM = ",-–—(«", .85              # what leaves a line open; how full a full line is


def _heads(lines: Sequence[str]) -> frozenset[str]:
    """Lines that come again and again next to the number of a page."""
    met, by_number = Counter(lines), Counter()
    for at, line in enumerate(lines):
        if any(_NUMBER.fullmatch(one) for one in lines[max(0, at - 1):at + 2] if one != line):
            by_number[line] += 1
    return frozenset(one for one, n in met.items() if n >= _AGAIN and " " in one
                     and by_number[one] * 2 > n)


def _numbers(lines: Sequence[str], heads: frozenset[str]) -> frozenset[int]:
    """Where the number of a page stands: beside its head."""
    return frozenset(at for at, line in enumerate(lines) if _NUMBER.fullmatch(line) and any(
        one in heads for one in lines[max(0, at - 1):at + 2]))


def unbroken(text: str) -> str:
    """The text with no head or number of a page in it, and its torn sentences whole."""
    from debilgi.config import thought_loose_enabled

    if "\n" not in text or not thought_loose_enabled():
        return text
    lines = [one.strip() for one in text.replace("\f", "\n").split("\n")]
    if heads := _heads(lines):
        numbers = _numbers(lines, heads)
        lines = [one for at, one in enumerate(lines) if one not in heads and at not in numbers]
    told: list[str] = []
    held: list[str] = []                  # what came between, till the sentence is closed
    at = 0
    while at < len(lines):
        told.append(lines[at])
        if held and _CLOSED.search(lines[at]):
            told += held
            held = []
        after = _after(lines, at)
        if after is not None:
            between = [one for one in lines[at + 1:after] if one and not _NUMBER.fullmatch(one)]
            held += between
            at = after
        else:
            at += 1
    return "\n".join(told + held)


def entries(text: str) -> list[str]:
    """The text parted where its writer began a new line though there was room on the old one («Вес:
    от 1 до 37 кг⏎Окрас: чёрный»). Where a line is only full, the sentence goes on in the next."""
    if "\n" not in text:
        return [text]
    lines = text.split("\n")
    width = max(map(len, lines))
    told, held = [], [lines[0]]
    for before, line in zip(lines, lines[1:], strict=False):
        first = line.split(maxsplit=1)[:1]
        if not line.strip() or not before.strip() or first and not _GOES_ON.match(line.lstrip()) and (
                before.rstrip()[-1] not in _OPEN and (
                    len(before) + 1 + len(first[0]) < width * _ROOM)):
            told.append("\n".join(held))
            held = []
        held.append(line)
    return [one for one in (*told, "\n".join(held)) if one.strip()]


def _after(lines: Sequence[str], at: int) -> int | None:
    """Where the sentence left open on this line goes on, if something came between."""
    if not lines[at] or _CLOSED.search(lines[at]) or _NUMBER.fullmatch(lines[at]):
        return None
    if len(lines[at].split()) < _SAYS:
        return None  # («хлеб⏎2⏎молоко» is a list)
    if at + 1 < len(lines) and _GOES_ON.match(lines[at + 1]):
        return None
    for to in range(at + 2, min(len(lines), at + 2 + _BETWEEN)):
        if not _GOES_ON.match(lines[to]):
            continue
        last = next((one for one in reversed(lines[at + 1:to]) if one), "")
        closed = not last or _NUMBER.fullmatch(last) or last.endswith(".")
        first = next((one for one in lines[at + 1:to] if one), "")
        # (a line that begins with a name may well go on the one before it)
        return to if closed and (not first or _NUMBER.fullmatch(first) or _CLOSED.search(last)
                                 or _NUMBER.fullmatch(last)) else None
    return None
