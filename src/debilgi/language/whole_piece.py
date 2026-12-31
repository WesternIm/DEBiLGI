"""A second look: the pieces the readers came to are tried on the question whole.

Each reader points at a word, and the word nearest to right is often not the right one, though the
right piece is among the next few. So those few are cut out, each is looked at as an answer — how
long it is, what it opens and ends with, how much of it the question itself has said, what stands
around it — and what these are worth was learnt from questions of people and the pieces they chose.
What is given is only what can be seen of a piece; no question has a rule of its own.

A piece is cut in two ways: as far as answers were seen to go on (``Edge``), and as a branch of the
line, a word with all that hangs on it (``held_together``). A branch also shows what the piece hangs
on: whether that is what the question asks about, and how many ties lie between them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations

from debilgi.config import thought_network_enabled
from debilgi.language import answer_kinds, voices
from debilgi.language.learnt_reader import Book, Edge, Reader, Seen, near

TRIED = 5  # so many pieces of each reader are tried
_LOOKED = 8  # so many are cut for that (two of them may come out the same)
_MARKS = frozenset(',.;:()«»—–-"!?[]')
_OPENS, _CLOSES = frozenset('(«"['), frozenset(')»"]')
_PAIRS = ("()", "«»", "[]")
_AGREE = (.2, .35, .5, .6, .7, .8, .9, .95, .98)
_NEAR = 40  # letters; a bracket shut further away is another story
_LONG = 160  # letters; a branch longer than that is no answer
_FULL = 12.0  # one word goes for another plainly (``said_for``)
_SOME = 0.2  # and so little is still something

_BEHIND, _PLAIN = 3.0, 2  # pieces so far behind the best are out; signs of more parts go alone
# who says it: the ties and doings, the look of the piece, the readers
_KIN = {"ties": ("v|", "d|", "same doing", "first thing", "c|"),
        "looks": ("said|", "ends said", "sides", "g|", "e|"),
        "readers": ("beside|", "parts|", "rules|", "who|", "line|")}

Piece = tuple[int, int, int]  # (which line, from, to)


@dataclass(frozen=True)
class Tried:
    question: Seen
    lines: Sequence[Seen]
    told: Sequence[float]  # how much of the question stands in each line
    pieces: Mapping[Piece, Mapping[str, float]]  # piece → who came to it, how far from their best
    tops: Mapping[str, float] = field(default_factory=dict)  # how much each reader's best is worth
    heard: Reader | None = None  # who knows how often questions say a word
    waited: str = ""  # the word that says what kind of answer is waited for


@lru_cache(maxsize=2048)
def tied(text: str, spans: tuple[tuple[int, int], ...]) -> Mapping[int, int]:
    """Each word of the line → the one it goes with (-1: the top of the line)."""
    from debilgi.language import by_places, held_together

    line = by_places.seen(text)
    own, at = [], 0  # (its words are parted a little otherwise than ours)
    for word in line.words:
        found = text.find(word, at)
        at = found + len(word) if found >= 0 else at
        own.append(next((i for i, (a, b) in enumerate(spans) if a <= found < b), None))
    onto: dict[int, int] = {}
    for tie in held_together.ties(line):
        word, to = own[tie.word], own[tie.goes_with] if tie.goes_with >= 0 else -1
        if word is not None and to is not None and to != word:
            onto.setdefault(word, to)
    return onto


def _branch(line: Seen, onto: Mapping[int, int], word: int) -> tuple[int, int]:
    """A word with all that hangs on it, as far as it lies together."""
    hang = defaultdict(list)
    for one, to in onto.items():
        hang[to].append(one)
    of_it, left = {word}, [word]
    while left:
        new = [one for one in hang[left.pop()] if one not in of_it]
        of_it.update(new)
        left += new
    a = b = word
    while a - 1 in of_it or a > 0 and not line.says(a - 1) and a - 2 in of_it:
        a -= 1
    while b + 1 in of_it or b + 1 < len(line.words) and not line.says(b + 1) and b + 2 in of_it:
        b += 1
    while b > word and not line.says(b) and line.words[b] not in _CLOSES:
        b -= 1
    while a < word and not line.says(a) and line.words[a] not in _OPENS:
        a += 1
    return line.spans[a][0], line.spans[b][1]


def _shut(line: Seen, a: int, b: int) -> tuple[int, int]:
    """A bracket opened in a piece is shut in it, and what is written with no gap is not cut in two:
    «67,4 ± 0,5 (км/с» goes on to «)/Мпк». One opened before its first word stays outside."""
    text = line.text
    for one, other in _PAIRS:
        inside = text[a:b]
        if inside.count(one) > inside.count(other):
            end = text.find(other, b)
            opened = a + inside.rfind(one)
            if end >= 0 and end - b <= _NEAR and one not in text[b:end]:
                b = end + 1
                while b < len(text) and (text[b].isalnum() or text[b] == "/"):
                    b += 1
            elif text[a:opened].strip():
                b = a + len(text[a:opened].rstrip(" ,"))
        elif inside.count(other) > inside.count(one):
            shut = a + inside.find(other)
            start = text.rfind(one, 0, a)
            if start >= 0 and a - start <= _NEAR and other not in text[start:a]:
                a = start
            elif text[shut + 1:b].strip():
                a = shut + 1 + len(text[shut + 1:b]) - len(text[shut + 1:b].lstrip(" ,"))
            else:
                b = shut
    return a, b


def _told_on(piece: Piece, question: Seen, lines: Sequence[Seen], edge: Edge) -> Piece:
    """«Какое значение?» — «большее значение 74,03»: where a piece ends with the very thing asked of
    and a number stands right after it, that number is what was asked."""
    k, a, b = piece
    line, thing = lines[k], edge.asked(question)[1]
    last = max((i for i, (start, _) in enumerate(line.spans) if start < b), default=0)
    if len(thing) > 3 and last + 1 < len(line.words) and near(thing, line.low[last]) and (
            line.low[last + 1][0].isdigit()):
        return k, *_shut(line, a, edge.grown(line, last + 1, question)[1])
    return piece


def _branches(lines: Sequence[Seen], words: Iterable[tuple[int, int, float]]):
    """The branches of these words, and of what each hangs on where that is no doing."""
    for k, n, far in words:
        line, onto = lines[k], tied(lines[k].text, lines[k].spans)
        up = onto.get(n, -1)
        over = line.parts[up] if up >= 0 else None
        for word in dict.fromkeys((n, n if up < 0 or over and over[1] == "verb" else up)):
            a, b = _shut(line, *_branch(line, onto, word))
            if b - a <= _LONG:
                yield (k, a, b), far


def cut(question: Seen, lines: Sequence[Seen], told: Sequence[float], readers: Mapping[str, Reader],
        edge: Edge, by_rules: Iterable[Piece] = ()) -> Tried:
    """The pieces the readers would take, the best of each first."""
    pieces: dict[Piece, dict[str, float]] = {}
    branches: dict[Piece, dict[str, float]] = {}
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
            mine.append((k, *_shut(lines[k], *edge.grown(lines[k], n, question))))
            pieces.setdefault(mine[-1], {}).setdefault(eyes, (mark - top) / spread)
            if len(mine) >= _LOOKED:
                break
        first = sorted(marks.items(), key=lambda one: -one[1])[:_LOOKED]
        for piece, far in _branches(lines, [(k, n, (m - top) / spread) for (k, n), m in first]):
            branches.setdefault(piece, {}).setdefault(f"t{eyes}", far)
    for piece in by_rules:
        pieces.setdefault(piece, {})["rules"] = 0.0
    pieces.update((piece, by) for piece, by in branches.items() if piece not in pieces)
    whole: dict[Piece, dict[str, float]] = {}
    for piece, by in pieces.items():
        for name, far in by.items():
            kept = whole.setdefault(_told_on(piece, question, lines, edge), {})
            kept[name] = max(far, kept.get(name, -math.inf))
    pieces = whole
    return Tried(question, lines, told, pieces, tops, readers.get("beside"),
                 answer_kinds.head(question.text, edge.asks))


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
    asked = _asked(tried, asks, named)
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
        ray.update(_hangs(tried, piece, inside, asked))
        ray.update(answer_kinds.signs(tried.waited, line.text[a:b]))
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


@dataclass(frozen=True, slots=True)
class _Asked:
    word: str
    named: Mapping[str, float]  # what the question names → how seldom questions say it
    doings: tuple[str, ...]
    numbers: tuple[str, ...]


def _asked(tried: Tried, asks: frozenset[str], named: Sequence[str]) -> _Asked:
    question, reader = tried.question, tried.heard or Reader("beside")
    of = reader.questions + 2
    return _Asked(
        Edge(asks=asks).asked(question)[0],
        {w: math.log(of / (reader.asked[w] + 1)) for w in named},
        tuple(w for w, part in zip(question.low, question.parts, strict=True)
              if w in named and part and part[1] in {"verb", "participle"}),
        tuple(w for w in named if w[0].isdigit()))


@lru_cache(maxsize=1 << 16)
def _goes(asked: str, told: str) -> float:
    """How far one word stands for the other: in another form, or as people ask of it."""
    from debilgi.language import pointed

    if near(asked, told):
        return 1.0
    if min(len(asked), len(told)) <= 3:
        return 0.0
    a, b, ways = pointed._lemma(asked)[0], pointed._lemma(told)[0], pointed._goes_for()
    return max(ways.get(b, {}).get(a, 0.0), ways.get(a, {}).get(b, 0.0)) / _FULL


def _up(onto: Mapping[int, int], word: int) -> list[int]:
    way = [word]
    while (to := onto.get(way[-1], -1)) >= 0 and to not in way:
        way.append(to)
    return way


def _hangs(tried: Tried, piece: Piece, inside: Sequence[int], asked: _Asked) -> dict[str, float]:
    """What the piece hangs on in its line, and whether all the question names is met there."""
    line, own = tried.lines[piece[0]], set(inside)
    onto = tied(line.text, line.spans)
    loose = [i for i in inside if i in onto and onto[i] not in own]
    head = max(loose, key=lambda i: (len(_below(onto, i, own)), -i)) if loose else inside[0]
    way = _up(onto, head)
    ray = {f"t|loose|{min(3, len(loose))}": 1.0}
    out = sum(i not in own and to in own and line.says(i) for i, to in onto.items())
    ray[f"t|kids|{min(2, out)}"] = 1.0
    doing = next((i for i in way[1:] if line.parts[i] and line.parts[i][1] in {
        "verb", "participle"}), None)
    same = "-" if not asked.doings else "none" if doing is None else str(_step(
        max(_goes(w, line.low[doing]) for w in asked.doings), (0.1, 0.3, 0.9)))
    ray[f"v|{same}"] = 2.0
    ray[f"v|{same}|{asked.word}"] = 1.0
    ray[f"v|{same}|{any(_goes(w, y) > 0.3 for w in asked.doings for y in line.low)}"] = 1.0
    away = []  # how many ties lie between the piece and what the question names
    for w in asked.named:
        ties = []
        for k, y in enumerate(line.low):
            if k not in own and _goes(w, y) > _SOME:
                other = _up(onto, k)
                ties += [n + other.index(i) for n, i in enumerate(way) if i in other][:1]
        away += [min(ties)] if ties else []
    ray[f"d|{min(6, min(away)) if away else '-'}"] = 1.5
    ray[f"d|mean|{min(8, round(sum(away) / len(away))) if away else '-'}"] = 1.0
    here = {*line.low, *(tried.lines[piece[0] - 1].low if piece[0] else ())}
    ray[f"n|{bool(asked.numbers)}|{any(n not in here for n in asked.numbers)}"] = 1.5
    have = sum(v for w, v in asked.named.items() if any(_goes(w, y) > _SOME for y in line.low)) / (
        sum(asked.named.values()) or 1.0)
    ray["c|have"] = 2.0 * have
    ray[f"c|{_step(have, (0.2, 0.4, 0.6, 0.8, 0.99))}"] = 1.0
    echo = any(near(w, line.low[head]) for w in asked.named)
    ray[f"e|{echo}|{min(3, len(inside))}"] = 1.5
    # the thing asked of said back («какое значение?» — «большее значение»), where a number, a name
    # or something else new stands in the piece or only outside it
    sorts = [any(line.words[i][0].isdigit() for i in some) + 2 * any(
        line.words[i][0].isupper() and i and not any(near(w, line.low[i]) for w in asked.named)
        for i in some) for some in (inside, [i for i in range(len(line.low)) if i not in own])]
    ray[f"g|{echo}|{sorts[0]}|{sorts[1]}"] = 1.5
    ray[f"g|{asked.word}|{echo}|{sorts[0]}"] = 1.5
    text = line.text[piece[1]:piece[2]]
    ray["b|" + "|".join(str(text.count(a) == text.count(b)) for a, b in ("()", "«»")) + (
        f"|{text.count(chr(34)) % 2}")] = 1.0
    by = tried.pieces[piece]
    ray[f"who|{'+'.join(sorted(w for w in by if w[0] == 't')) or '-'}|{len(by)}"] = 1.0
    return ray


def _below(onto: Mapping[int, int], word: int, own: set[int]) -> list[int]:
    return [i for i in own if word in _up(onto, i)]


def same(one: Piece, other: Piece) -> bool:
    """Two pieces that give one answer: the most of each is in both."""
    long = one[2] - one[1] + other[2] - other[1]
    return one[0] == other[0] and 4 * (min(one[2], other[2]) - max(one[1], other[1])) >= long


def there(marks: Mapping[Piece, float], best: Piece, tried: Tried) -> dict[str, float]:
    """What tells that an answer is there at all. The best of the pieces is the best one even where
    none answers; then it is worth little to the readers themselves, or stands in a line that others
    are nearer to the question than. Pieces that give one answer stand up for each other; only one
    that gives another is against it."""
    mark, at, told = marks[best], best[0], tried.told
    odds = {piece: math.exp(m - mark) for piece, m in marks.items()}
    every = sum(odds.values())
    alike = {piece for piece in marks if same(piece, best)}
    sure = 1.0 / every
    one = sum(odds[piece] for piece in alike) / every
    line = sum(v for piece, v in odds.items() if piece[0] == at) / every
    against = min(9.0, mark - max((m for piece, m in marks.items() if piece not in alike),
                                  default=-math.inf))
    ray = {"always": 1.0, "sure": 2 * sure - 1, "mark": mark / 3,
           "gap": max(told) - told[at], "told": max(told),
           f"told|{_step(max(told), (.05, .1, .15, .2, .3, .4, .55, .75))}": 1.0,
           f"sure|{_step(sure, (.12, .2, .3, .4, .5, .6, .7, .8, .9, .97))}": 1.0,
           f"mark|{math.floor(mark)}": 1.0,
           f"gap|{_step(max(told) - told[at], (.01, .1, .25, .5))}": 1.0,
           "one": 2 * one - 1, "line": 2 * line - 1, "against": min(against, 5) / 3,
           f"one|{_step(one, _AGREE)}": 1.0, f"line|{_step(line, _AGREE)}": 1.0,
           f"against|{_step(against, (.2, .5, 1, 1.5, 2, 3, 4))}": 1.0}
    if tried.waited and (fits := answer_kinds.fits(
            tried.waited, tried.lines[at].text[best[1]:best[2]])) is not None:
        ray["fits"], ray[f"fits|{round(fits)}"] = fits / 3, 1.0
    for who, top in tried.tops.items():
        ray[f"{who}|top"] = top / 5
        ray[f"{who}|top|{math.floor(top / 1.5)}"] = 1.0
    return ray


def _likely(worth: Mapping[str, float], ray: Mapping[str, float]) -> float:
    return 1.0 / (1.0 + math.exp(-sum(worth.get(name, 0.0) * v for name, v in ray.items())))


def heard_together(ray: Iterable[str]) -> Iterable[str]:
    """What different ones say of a piece, taken two at a time: that a reader points here and that
    it hangs on the doing asked of may say more, or less, than both said apart. Two that look at
    the same thing are not paired."""
    said = sorted((name, kin) for name in ray for kin, begins in _KIN.items()
                  if name.startswith(begins) and name.count("|") <= _PLAIN and "far" not in name)
    for (one, kin), (other, else_) in combinations(said, 2):
        if kin != else_:
            yield f"{one}&{other}"


def weighed(rays_: Mapping[Piece, Mapping[str, float]], book: Book) -> dict[Piece, float]:
    """How much all that is seen speaks for each piece; pairs are heard only among the best."""
    get, both = book.whole.get, book.both.get
    marks = {piece: sum(get(name, 0.0) * v for name, v in ray.items())
             for piece, ray in rays_.items()}
    if not book.both:
        return marks
    return heard(marks, lambda piece: sum(
        both(name, 0.0) for name in heard_together(rays_[piece])))


def heard(marks: Mapping[Piece, float], more: Callable[[Piece], float]) -> dict[Piece, float]:
    """The best of the pieces, weighed again with what else is said of them. That only tells which
    of them it is: how good the best one is stays as it was."""
    if not marks:
        return {}
    top = max(marks.values())
    best = {piece: m + more(piece) for piece, m in marks.items() if m > top - _BEHIND}
    over = max(best.values()) - top
    return {**marks, **{piece: m - over for piece, m in best.items()}}


def with_the_voices(rays_: Mapping[Piece, Mapping[str, float]], tried: Tried,
                    book: Book) -> dict[Piece, float]:
    """(``DEBILGI_THOUGHT_NETWORK``) All are heard at once: the old signs each by itself and by
    two, and those who know other things than the line."""
    get, both, worth = book.whole.get, book.both.get, voices.worth().get
    marks = {piece: sum(get(name, 0.0) * v for name, v in ray.items())
             for piece, ray in rays_.items()}
    asked = voices.Asked(tried.question, tried.lines, book.asks)

    def more(piece: Piece) -> float:
        (at, a, b), ray = piece, rays_[piece]
        return sum((both(name, 0.0) + worth(name, 0.0)) * v for name, v in said_of(
            asked, ray, at, tried.lines[at].text, a, b))

    return heard(marks, more)


def said_of(asked: voices.Asked, ray: Mapping[str, float], at: int,
            line: str, a: int, b: int) -> Iterator[tuple[str, float]]:
    """All that anyone at the table says of a piece: each sign, and how much of it there is."""
    yield from ray.items()
    for name in heard_together(ray):
        yield name, 1.0
    for name in voices.company(voices.signs(asked, at, line[a:b], line, a), known(ray)):
        yield name, 1.0


def known(ray: Iterable[str]) -> list[str]:
    """The signs of those who have long sat at the table."""
    begins = tuple(one for those in _KIN.values() for one in those)
    return [name for name in ray if name.startswith(begins)]


def chosen(tried: Tried, book: Book, passed: int = 0) -> tuple[Piece, float] | None:
    """The piece that fits best, and how often such a one was right. ``passed``: so many of his
    best were turned down, and what stands elsewhere is looked at."""
    seen_ = rays(tried, book.asks)
    # (what the voices are worth was learnt on top of a book that hears pairs already)
    network = bool((book.both or book.from_asks) and thought_network_enabled() and voices.worth())
    marks = with_the_voices(seen_, tried, book) if network else weighed(seen_, book)
    for _ in range(passed):
        if marks:
            line, a, b = max(marks, key=marks.__getitem__)
            marks = {one: mark for one, mark in marks.items()
                     if one[0] != line or one[2] <= a or one[1] >= b}
    if not marks:
        return None
    best = max(marks, key=marks.__getitem__)
    if network and voices.sure():
        return best, _likely(voices.sure(), there(marks, best, tried))
    sure = 1.0 / sum(math.exp(m - marks[best]) for m in marks.values())
    if book.there:
        sure = _likely(book.there, there(marks, best, tried))
    return best, next((right for least, right in reversed(book.whole_trust) if sure >= least), 0.0)


__all__ = ["Piece", "Tried", "chosen", "cut", "heard", "heard_together", "known", "rays",
           "said_of", "same", "there", "weighed", "with_the_voices"]
