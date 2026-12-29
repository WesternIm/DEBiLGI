"""The whole line held together: every word goes with some word of it, and none is passed over
(``DEBILGI_THOUGHT_LOOSE``).

Each word pulls to the others by what is seen of the two: their forms, whether they agree, how near
they stand, what is between them, how they end. What each sign is worth was learnt from lessons,
sentences that people took apart: where the line came out otherwise, the signs of the right tie grew
and those of the wrong one faded (``scripts/offline/learnt/together.py``,
``books/together.ru.json.gz``). There are no layers, and every weight can be read. Then the line is
held together at once: one word is its top, and no tie crosses another, so a word whose own pull
was weak goes where those that are sure left it room.

A tie is a guess, and how far it is before the next one says how good: ``Tie.ahead``."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache

from debilgi.language import by_places as places
from debilgi.language.tokenizer import in_general

TOP = -1
SURE = 5.0  # so far before the next one a tie is taken for known, below it is a guess


@dataclass(frozen=True, slots=True)
class Tie:
    word: int
    goes_with: int  # ``TOP`` where the line is told by it
    ahead: float


@lru_cache(maxsize=1)
def weights() -> dict[str, float]:
    try:
        with gzip.open(places._BOOKS / "together.ru.json.gz", "rt", encoding="utf-8") as told:
            return json.load(told)
    except (OSError, ValueError):
        return {}


def _apart(line, a: int, b: int) -> int:
    return sum(not line.low[x][0].isalnum() for x in range(min(a, b) + 1, max(a, b)))


def _short(line, i: int) -> str:
    if i < 0:
        return "TOP"
    one = line.looks[i]
    return one.doing.kind if one.doing else one.part


def _form(line, i: int) -> str:
    return "TOP" if i < 0 else _short(line, i) + "|" + "/".join(
        sorted(c[:3] for c in line.looks[i].cases))[:14]


def signs(line: places.Line, i: int, j: int):
    """What is seen of a word and of the one it may go with."""
    looks, low = line.looks, [in_general(word) for word in line.low]
    one, two = looks[i], looks[j] if j >= 0 else None
    small = places.brought_by(line, i) if one.thing else None
    by = "" if small is None else low[small]
    a, b, form, onto = _short(line, i), _short(line, j), _form(line, i), _form(line, j)
    word, other = low[i], low[j] if j >= 0 else "TOP"
    name = two.doing.lemma if two is not None and two.doing else other
    side, far, marks, past, between = "0", 0, 0, 0, ""
    if two is not None:
        side, far = "R" if j > i else "L", min(7, abs(i - j))
        marks = min(2, _apart(line, i, j))
        past = min(2, sum(min(i, j) < x < max(i, j) for x in line.doings))
        between = "+".join(sorted({_short(line, x) for x in range(min(i, j) + 1, max(i, j))}))[:60]
    like = "-" if two is None or not one.cases or not two.cases else bool(one.cases & two.cases)
    goes = "-" if two is None or two.doing is None or not one.named else places._goes(
        one.named, two.doing)

    def at(x):
        return _short(line, x) if 0 <= x < len(low) else "^"

    left, right = at(i - 1), at(i + 1)
    to_left, to_right = (at(j - 1), at(j + 1)) if j >= 0 else ("^", "^")
    pair = f"{a}|{b}|{side}"
    found = (
        f"0{form}|{by[:6]}|{onto}|{side}", f"1{pair}|{by[:6]}|{min(far, 5)}|{marks}",
        f"2{pair}|{past}|{marks}", f"3{word}|{b}|{side}{min(far, 5)}", f"4{pair}|{by[:6]}|{left}",
        f"5{by or form}|{name}", f"a{pair}|{like}|{far}", f"b{pair}|{left}|{to_left}",
        f"c{pair}|{right}|{to_right}", f"d{pair}|{right}|{to_left}", f"e{pair}|{left}|{to_right}",
        f"f{pair}|{between}", f"g{form}|{b}|{side}|{goes}|{far}", f"h{word}|{other}",
        f"i{word}|{b}|{side}", f"j{a}|{other}|{side}", f"k{word[-3:]}|{b}|{side}|{like}",
        f"l{a}|{other[-3:]}|{side}|{like}", f"m{a}|{side}|{far}", f"n{form}|{onto}|{side}")
    return (*found, f"o{by}|{other}", f"p{by}|{b}|{form}|{far}") if by else found


def pulls(line: places.Line, book: dict[str, float] | None = None) -> dict[int, dict[int, float]]:
    """How much each word pulls to each other one, and to be the top."""
    book = weights() if book is None else book
    words = [i for i, one in enumerate(line.looks) if one.part != "mark"]
    return {i: {j: sum(book.get(s, 0.0) for s in signs(line, i, j))
                for j in (TOP, *words) if j != i} for i in words}


def held(pull: dict[int, dict[int, float]]) -> dict[int, int]:
    """Which word each goes with, so that all together pull the most: one top, no tie crosses
    another. (Eisner 1996)"""
    names = [TOP, *pull]
    size, never = len(names), -1e9
    if size == 1:
        return {}
    whole = [[[0.0 if a == b else never] * 2 for b in range(size)] for a in range(size)]
    open_ = [[[never] * 2 for _ in range(size)] for _ in range(size)]
    back = {}

    def tie(a, b):
        return pull[names[b]].get(names[a], -1e6) if b else never

    for width in range(1, size):
        for a in range(size - width):
            b = a + width
            # (the top of the line is one)
            worth, at = max((whole[a][q][1] + whole[q + 1][b][0], q)
                            for q in (range(a, b) if a else (0,)))
            open_[a][b] = [worth + tie(b, a), worth + tie(a, b)]
            back[a, b, "tie"] = at
            whole[a][b][0], back[a, b, 0] = max(
                (whole[a][q][0] + open_[q][b][0], q) for q in range(a, b))
            ends = range(a + 1, b + 1)
            whole[a][b][1], back[a, b, 1] = max(
                (open_[a][q][1] + whole[q][b][1], q) for q in ends)
    found, left = {}, [(0, size - 1, 1, True)]
    while left:
        a, b, right, done = left.pop()
        if a == b:
            continue
        if done:
            at = back[a, b, right]
            left += [(a, at, 1, False), (at, b, 1, True)] if right else [
                (a, at, 0, True), (at, b, 0, False)]
        else:
            found[names[b] if right else names[a]] = names[a] if right else names[b]
            at = back[a, b, "tie"]
            left += [(a, at, 1, True), (at + 1, b, 0, True)]
    return found


@lru_cache(maxsize=2048)
def ties(line: places.Line) -> tuple[Tie, ...]:
    """Every word of the line with the one it goes with."""
    if not weights() or len(line.words) > places._MOST:
        return ()
    pull = pulls(line)

    def ahead(i: int, to: int) -> float:
        # (there is one top: who else could be it is asked of the words, not of their ties)
        rest = [one[TOP] for j, one in pull.items() if j != i] if to == TOP else [
            worth for j, worth in pull[i].items() if j not in {to, TOP}]
        return pull[i][to] - max(rest, default=0.0)

    return tuple(Tie(i, to, ahead(i, to)) for i, to in sorted(held(pull).items()))


__all__ = ["SURE", "TOP", "Tie", "held", "pulls", "signs", "ties"]
