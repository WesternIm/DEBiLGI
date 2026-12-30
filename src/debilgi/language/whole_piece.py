"""A second look: the pieces the readers came to are tried on the question whole.

Each reader points at a word, and the word nearest to right is often not the right one, though the
right piece is among the next few. So those few are cut out, each is looked at as an answer — how
long it is, what it opens and ends with, how much of it the question itself has said, what stands
around it — and what these are worth was learnt from questions of people and the pieces they chose.
What is given is only what can be seen of a piece; no question has a rule of its own.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from debilgi.language.learnt_reader import Book, Edge, Reader, Seen, near

TRIED = 5  # so many pieces of each reader are tried
_LOOKED = 8  # so many are cut for that (two of them may come out the same)
_MARKS = frozenset(',.;:()«»—–-"!?[]')

Piece = tuple[int, int, int]  # (which line, from, to)


@dataclass(frozen=True)
class Tried:
    question: Seen
    lines: Sequence[Seen]
    told: Sequence[float]  # how much of the question stands in each line
    pieces: Mapping[Piece, Mapping[str, float]]  # piece → who came to it, how far from their best
    tops: Mapping[str, float] = field(default_factory=dict)  # how much each reader's best is worth


def cut(question: Seen, lines: Sequence[Seen], told: Sequence[float], readers: Mapping[str, Reader],
        edge: Edge, by_rules: Iterable[Piece] = ()) -> Tried:
    """The pieces the readers would take, the best of each first."""
    pieces: dict[Piece, dict[str, float]] = {}
    tops: dict[str, float] = {}
    for eyes, reader in readers.items():
        marks = reader.marks(question, list(lines))
        if not marks:
            continue
        top = tops[eyes] = max(marks.values())
        spread = math.sqrt(sum((m - top) ** 2 for m in marks.values()) / len(marks)) or 1.0
        mine: list[Piece] = []
        for (k, n), mark in sorted(marks.items(), key=lambda one: -one[1]):
            a, b = lines[k].spans[n]
            if any(line == k and a >= start and b <= end for line, start, end in mine):
                continue
            mine.append((k, *edge.grown(lines[k], n, question)))
            pieces.setdefault(mine[-1], {}).setdefault(eyes, (mark - top) / spread)
            if len(mine) >= _LOOKED:
                break
    for piece in by_rules:
        pieces.setdefault(piece, {})["rules"] = 0.0
    return Tried(question, lines, told, pieces, tops)


def _step(value: float, steps: Sequence[float]) -> int:
    return sum(value >= s for s in steps)


def rays(tried: Tried, asks: frozenset[str]) -> dict[Piece, dict[str, float]]:
    """What is seen of each piece beside the question."""
    question, pieces = tried.question, tried.pieces
    word, after = Edge(asks=asks).asked(question)
    named = [w for i, w in enumerate(question.low) if question.says(i) and w not in asks
             and (len(w) > 3 or w[0].isdigit())]
    order = {who: sorted((p for p in pieces if who in pieces[p]), key=lambda p: -pieces[p][who])
             for who in dict.fromkeys(name for by in pieces.values() for name in by)}
    out = {}
    for piece in dict.fromkeys(p for one in order.values() for p in one[:TRIED]):
        at, a, b = piece
        line = tried.lines[at]
        inside = [i for i, (start, end) in enumerate(line.spans) if end > a and start < b]
        if not inside:
            continue
        ray = {}
        for who in ("beside", "parts", "rules"):
            far = pieces[piece].get(who)
            ray[f"{who}|{'no' if far is None else min(order[who].index(piece), 4)}"] = 1.0
            if far is not None:
                ray[f"{who}|far"] = far
        over = [p for p in pieces if p != piece and p[0] == at and p[1] < b and p[2] > a]
        ray[f"met|{min(3, len(over))}|{len({w for p in (piece, *over) for w in pieces[p]})}"] = 1.0
        ray[f"line|{sum(m > tried.told[at] for m in tried.told)}"] = 1.0
        ray["line told"] = 2.0 * tried.told[at] / max(tried.told)
        ray.update(dict.fromkeys(_shape(line, inside, named, word, after), 1.0))
        out[piece] = ray
    return out


def _shape(line: Seen, inside: Sequence[int], named: Sequence[str], word: str, after: str):
    low = [line.low[i] for i in inside]
    parts = [line.parts[i] for i in inside]
    known = [p for p in parts if p]
    first, last = inside[0], inside[-1]
    size = _step(len(low), (2, 3, 4, 6, 9, 14))
    said = [any(near(w, y) for w in named) for y in low]
    tells = [len(y) > 3 or y[0].isdigit() for y in low]
    old = _step(sum(s and t for s, t in zip(said, tells, strict=True)) / max(1, sum(tells)),
                (0.01, 0.34, 0.51, 0.99))
    yield f"said|{old}"
    yield f"said|{old}|{size}"
    yield f"{word}|said|{old}"
    yield f"ends said|{said[0]}|{said[-1]}"
    before = line.low[first - 1] if first else "^"
    behind = line.low[last + 1] if last + 1 < len(line.low) else "$"
    for asked in (word, "*"):
        yield f"{asked}|size|{size}"
        yield f"{asked}|numbers|{min(2, sum(y[0].isdigit() for y in low))}"
        yield f"{asked}|names|{min(2, sum(line.words[i][0].isupper() for i in inside if i))}"
        yield f"{asked}|does|{any(p[1] == 'verb' for p in known)}"
        yield f"{asked}|marks|{min(2, sum(y in _MARKS for y in low))}"
        yield f"{asked}|before|{before}"
        yield f"{asked}|after|{behind}"
    yield f"sides|{before in _MARKS or not first}|{behind in _MARKS or behind == '$'}"
    opens = parts[0][1:3] if parts[0] else low[0]
    ends = parts[-1][1:3] if parts[-1] else low[-1] if not tells[-1] else "?"
    yield f"{word}|opens|{opens}"
    yield f"{word}|ends|{ends}"
    yield f"{word} {after}|opens|{opens}"
    head = next((p for p in known if p[1] in {"noun", "number"}), known[0] if known else None)
    if head is not None:
        yield f"{word}|head|{head[0]}|{head[1]}|{head[2]}"
        yield f"{word} {after}|head|{head[1]}|{head[2]}"
        for mark in head[3]:
            yield f"{word}|mark|{mark}"
    # how near stands what the question names
    away = [min((max(first - k, k - last, 0) for k, y in enumerate(line.low) if near(w, y)),
                default=99) for w in named]
    if away:
        # (the first named is mostly what is asked of: «в каком стиле», «какая премия»)
        far = _step(away[0], (1, 2, 3, 5, 9, 50))
        yield f"first thing|{far}"
        yield f"{word}|first thing|{far}|{after == named[0]}"
    outside = [d for d in away if 0 < d < 50]
    yield f"away|{_step(sum(outside) / len(outside), (2, 4, 7, 12, 20)) if outside else '-'}"
    there = [k for k, y in enumerate(line.low) if len(y) > 3 and not first <= k <= last
             and any(near(w, y) for w in named)]
    yield (f"around|{any(first - 5 <= k < first for k in there)}|"
           f"{any(last < k <= last + 5 for k in there)}")
    event = line.event[first]
    same = sum(line.event[k] == event for k in there) / max(1, len(there))
    yield f"same doing|{_step(same, (0.01, 0.34, 0.67, 0.99))}"


def there(sure: float, mark: float, tops: Mapping[str, float], told: Sequence[float], at: int):
    """What tells that an answer is there at all. The best of the pieces is the best one even where
    none answers; then it is worth little to the readers themselves, or stands in a line that others
    are nearer to the question than."""
    ray = {"always": 1.0, "sure": 2 * sure - 1, "mark": mark / 3,
           "gap": max(told) - told[at],
           f"sure|{_step(sure, (.12, .2, .3, .4, .5, .6, .7, .8, .9, .97))}": 1.0,
           f"mark|{math.floor(mark)}": 1.0,
           f"gap|{_step(max(told) - told[at], (.01, .1, .25, .5))}": 1.0}
    for who, top in tops.items():
        ray[f"{who}|top"] = top / 5
        ray[f"{who}|top|{math.floor(top / 1.5)}"] = 1.0
    return ray


def chosen(tried: Tried, book: Book) -> tuple[Piece, float] | None:
    """The piece that fits best, and how often such a one was right."""
    get = book.whole.get
    marks = {piece: sum(get(name, 0.0) * v for name, v in ray.items())
             for piece, ray in rays(tried, book.asks).items()}
    if not marks:
        return None
    best = max(marks, key=marks.__getitem__)
    sure = 1.0 / sum(math.exp(m - marks[best]) for m in marks.values())
    if book.there:
        ray = there(sure, marks[best], tried.tops, tried.told, best[0])
        sure = 1.0 / (1.0 + math.exp(-sum(book.there.get(name, 0.0) * v for name, v in ray.items())))
    return best, next((right for least, right in reversed(book.whole_trust) if sure >= least), 0.0)


__all__ = ["Piece", "Tried", "chosen", "cut", "rays", "there"]
