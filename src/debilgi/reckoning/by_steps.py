"""The wire from reading to reckoning: a task told in words is reckoned step by step
(``DEBILGI_THOUGHT_STEPS``).

What lights it: a question that is to be reckoned and not read (``to_be_reckoned``), over lines with
numbers. What it takes: each number with its thing, its doing and who does it, from the learnt ties
of the line (``language.held_together``), past the strict reading, which loses two numbers of three.
What it gives: a number, how it was come to, and how far it may be trusted, to the board
(``language.thought_board``). What falls without it: the board answers a sum with a piece of it.

At every moment two of what is known go together by one of the four doings, or it is enough. What
speaks for each was learnt from how people solved such tasks, one step after another, and from
whether what he tried came out (``scripts/offline/learnt/steps.py``, ``books/steps.ru.npz``). There
are no layers and no kinds of tasks; which words are numbers («вдвое», «дюжина», «минута») was
learnt from the same."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from zlib import crc32

import numpy as np

SIZE = 1 << 20
DOINGS = "+-*/"
WIDE, LONG = 5, 6  # so many ways are kept at once, and none has more steps
_TOLD_LAST, _MOST_LINES = 3, 16
_MOST_NUMBERS = 14  # (more of them is a table, not a task)
_NUMBER = re.compile(r"\$?(\d+(?:[.,]\d+)?)(?:/(\d+))?(%?)(?:[.\-]|-[а-яё]{5,})?")
_PERCENT = "процент"
_HOW_MANY = frozenset({"сколько", "какой", "каков"})


def ids(names: Sequence[str]) -> np.ndarray:
    return np.array([crc32(name.encode()) % SIZE for name in names], np.int64)


@dataclass(frozen=True)
class Book:
    unary: np.ndarray  # (of a doing, one side of it) by what is seen of what stands there
    pair: np.ndarray
    asked: np.ndarray
    used: np.ndarray
    enough: np.ndarray
    names: np.ndarray
    mine: np.ndarray
    words: dict[str, float]
    trust: np.ndarray  # how often it was right, by how sure it was


@lru_cache(maxsize=1)
def book() -> Book | None:
    from debilgi.language.distributional import ready_book

    path = ready_book("steps.ru.npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as told:
        whole = {}
        for name in ("unary", "pair", "asked", "enough", "names", "mine"):
            rows = int(told[f"{name}_rows"])
            table = np.zeros((rows, SIZE), np.float32)
            table[told[f"{name}_row"], told[f"{name}_at"]] = told[f"{name}_worth"] * float(
                told[f"{name}_scale"])
            whole[name] = table if name in {"unary", "pair", "asked"} else table[0]
        return Book(used=told["used"], trust=told["trust"], words=dict(zip(
            told["words"].tolist(), told["words_worth"].tolist(), strict=True)), **whole)


# --- what is told: words with their ties, and the numbers among them


@dataclass(frozen=True)
class Told:
    """A sentence: its words, what each is, and the one each goes with."""

    text: str
    words: tuple[str, ...]
    lemmas: tuple[str, ...]
    parts: tuple[str, ...]
    things: tuple[bool, ...]
    doings: tuple[bool, ...]
    named: tuple[bool, ...]
    whose: tuple[bool, ...]
    many: tuple[float | None, ...]
    goes: tuple[int, ...]  # -1: the top; -9: a mark, with no tie


@lru_cache(maxsize=1 << 15)
def _known(word: str):
    from debilgi.language import by_places
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.reckoning.shares import _counted

    def lemma(said: str) -> str:
        best = DEFAULT_MORPHOLOGY.best(said)
        return (said if best is None else best.lemma).replace("ё", "е")

    seen = by_places.look(word)
    many = _counted(word) if len(word) > 2 and word[0].isalpha() else None
    return (lemma(word.lower()), seen.part, bool(seen.thing), seen.doing is not None,
            "nominative" in seen.cases, "genitive" in seen.cases,
            None if many is None else float(many))


@lru_cache(maxsize=512)
def tied(sentence: str) -> Told:
    from debilgi.language import by_places, held_together

    line = by_places.seen(sentence)
    up = {tie.word: tie.goes_with for tie in held_together.ties(line)}
    known = [_known(word) for word in line.words]
    return Told(sentence, line.words, *(tuple(column) for column in zip(*known, strict=True)),
                goes=tuple(up.get(i, -9) for i in range(len(line.words))))


def sentences(text: str) -> tuple[Told, ...]:
    from debilgi.language.unread_parts import sentences_of

    text = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(\d)([^\W\d_])", r"\1 \2", text)
    return tuple(told for one in sentences_of(text) if one.strip() and (told := tied(one)).words)


@dataclass(frozen=True)
class Item:
    """A number of the text with where it stands."""

    value: float
    line: int
    at: int
    kind: str  # ц: digits, д: a share, %: of a hundred, с: a counting word, в: learnt, 1: one
    thing: str = ""
    top: str = ""
    doing: str = ""
    who: str = ""
    small: str = ""
    of: str = ""
    word: str = ""
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    piece: tuple[str, ...] = ()


def _value(said: str) -> float:
    return float(re.sub(r",(?=\d{3}(?!\d))", "", said).replace(",", "."))


def numbers(lines: Sequence[Told], words: dict[str, float]) -> list[Item]:
    found = []
    for n, line in enumerate(lines):
        i = 0
        while i < len(line.words):
            value, kind, end = None, "", i
            if (said := _NUMBER.fullmatch(line.words[i])) is not None:
                value, kind = _value(said[1]), "ц"
                if said[2] and float(said[2]):
                    value, kind = value / float(said[2]), "д"
                elif i + 2 < len(line.words) and line.words[i + 1] == "/" and re.fullmatch(
                        r"\d+(?:[.,]\d+)?", line.words[i + 2]) and _value(line.words[i + 2]):
                    value, kind, end = value / _value(line.words[i + 2]), "д", i + 2
                if said[3] or end + 1 < len(line.words) and (
                        line.words[end + 1] == "%" or line.lemmas[end + 1].startswith(_PERCENT)):
                    value, kind = value / 100, kind + "%"
            elif line.many[i] not in {None, 1.0}:
                value, kind = line.many[i], "с"
            elif line.lemmas[i] in words:
                value, kind = words[line.lemmas[i]], "в"
            if value is not None:
                found.append(_placed(line, n, i, end, value, kind))
            i = end + 1
    return found


def _about(line: Told, at: int) -> dict[str, str]:
    """The thing a number is of, what is over it, the doing, and who does it, by the ties."""
    goes, up = line.goes, line.goes[at] if line.goes[at] != -9 else -1
    thing = up if up >= 0 and not line.doings[up] else None
    top, over, steps = thing, up, 0
    while over >= 0 and not line.doings[over] and steps < 6:
        top, over, steps = over, goes[over], steps + 1
    doing = over if over >= 0 and line.doings[over] else None

    def under(head: int | None, fits) -> list[int]:
        return [i for i, to in enumerate(goes) if to == head and fits(i)]

    who, now, steps = "", doing, 0
    while now is not None and now >= 0 and steps < 4:
        if (named := under(now, lambda i: line.things[i] and line.named[i] and i not in {
                thing, top})):
            who = line.lemmas[min(named, key=lambda i: abs(i - now))]
            break
        now, steps = goes[now], steps + 1
    small = under(at if thing is None else thing, lambda i: line.parts[i] == "preposition")
    of = [] if thing is None else under(thing, lambda i: line.things[i] and line.whose[i])

    def name(i: int | None) -> str:
        return "" if i is None else line.lemmas[i]

    return {"thing": name(thing), "top": name(top), "doing": name(doing), "who": who,
            "small": name(small[0] if small else None), "of": name(of[0] if of else None)}


def _placed(line: Told, n: int, at: int, end: int, value: float, kind: str) -> Item:
    size = len(line.words)
    start = max([i for i in range(at) if line.parts[i] == "mark"], default=-1) + 1
    stop = min([i for i in range(end + 1, size) if line.parts[i] == "mark"], default=size)
    return Item(value, n, at, kind, **_about(line, at), word=line.lemmas[at] if kind == "в" else "",
                before=line.lemmas[max(0, at - 3):at], after=line.lemmas[end + 1:end + 4],
                piece=tuple(sorted({one for one in line.lemmas[start:stop]
                                    if not one[:1].isdigit()})))


@dataclass(frozen=True)
class Asked:
    line: int
    thing: str
    doing: str
    who: str
    words: tuple[str, ...]
    first: tuple[str, ...]


def asked_of(lines: Sequence[Told]) -> Asked:
    at = max([i for i, one in enumerate(lines) if one.text.rstrip().endswith("?")],
             default=len(lines) - 1)
    line = lines[at]
    how = [i for i, one in enumerate(line.lemmas) if one in _HOW_MANY]
    start = how[-1] if how else 0
    words = tuple(one for one, part in zip(
        line.lemmas[start:], line.parts[start:], strict=True) if part != "mark")
    if not how:
        return Asked(at, "", "", "", words, words[:3])
    of = _about(line, start)
    return Asked(at, of["thing"], of["doing"], of["who"], words, line.lemmas[start + 1:start + 4])


# --- a moment: what is known by now, and what may be done with it


def reckon(doing: str, a: float, b: float) -> float | None:
    if doing == "/":
        return a / b if b else None
    return a + b if doing == "+" else a - b if doing == "-" else a * b


@dataclass(frozen=True)
class Made:
    doing: str
    a: int
    b: int
    deep: int
    inside: str


@dataclass
class Moment:
    items: list[Item]
    asked: Asked
    values: list[float] = field(default_factory=list)
    made: list[Made] = field(default_factory=list)
    used: list[int] = field(default_factory=list)
    things: list[str] = field(default_factory=list)
    doings: list[frozenset[str]] = field(default_factory=list)
    who: list[str] = field(default_factory=list)
    seen: list[np.ndarray] = field(default_factory=list)
    question: np.ndarray | None = None
    pairs: dict = field(default_factory=dict)

    @classmethod
    def of(cls, lines: Sequence[Told], words: dict[str, float]) -> Moment:
        items = [*numbers(lines, words), Item(1.0, -1, -1, "1")]
        asked = asked_of(lines)
        here = cls(items, asked, [one.value for one in items], [], [0] * len(items),
                   [one.thing for one in items],
                   [frozenset({one.doing} - {""}) for one in items], [one.who for one in items])
        same = Counter(one.thing for one in items)
        here.seen = [ids(_of_item(one, asked, same)) for one in items]
        here.question = ids([
            "0", *(f"q{w}" for w in asked.words), *(f"n{w}" for w in asked.first),
            "n0n1" + "_".join(asked.first[:2]), f"qt{asked.thing}", f"qd{asked.doing}",
            f"k{min(6, len(items))}"])
        return here

    def after(self, doing: str, a: int, b: int, book: Book | None, value: float | None = None,
              name: str | None = None) -> Moment:
        size = len(self.items)
        ago = [self.made[i - size] for i in (a, b) if i >= size]
        made = Made(doing, a, b, 1 + max((one.deep for one in ago), default=0), "".join(
            self.made[i - size].doing if i >= size else "n" for i in (a, b)))
        value = reckon(doing, self.values[a], self.values[b]) if value is None else value
        name = self.called(doing, a, b, book) if name is None else name
        used = [n + (i == a) + (i == b) for i, n in enumerate(self.used)]
        doings = self.doings[a] | self.doings[b]
        new = Moment(self.items, self.asked, [*self.values, value], [*self.made, made], [*used, 0],
                     [*self.things, name], [*self.doings, doings],
                     [*self.who, self.who[a] if self.who[a] == self.who[b] else ""], self.seen,
                     self.question, self.pairs)
        new.seen = [*self.seen, ids(new._of_made())]
        return new

    def _of_made(self) -> list[str]:
        """What is seen of what was reckoned last."""
        made, value, thing, asked = self.made[-1], self.values[-1], self.things[-1], self.asked
        named = [thing] if thing else []
        return ["0", "R", f"o{made.doing}", f"oo{made.doing}{made.inside}",
                f"d{min(4, made.deep)}", f"qt{bool(asked.thing) and asked.thing in named:d}",
                f"nt{len(named)}", f"vc{value < 1:d}{abs(value - round(value)) < 1e-6:d}",
                *(f"th{w}" for w in named), *(f"dg{w}" for w in sorted(self.doings[-1])),
                *(f"o{made.doing}th{w}" for w in named)]

    def called(self, doing: str, a: int, b: int, book: Book | None) -> str:
        """What comes out is called as one of the two: «5 коробок» by «6 яблок» are apples."""
        one, two = self.things[a], self.things[b]
        if one == two or book is None:
            return one
        for_one, for_two = (book.names[f].sum() * len(f) ** -0.5 for f in (
            self.name_signs(doing, a, b, a), self.name_signs(doing, a, b, b)))
        return one if for_one >= for_two else two

    def name_signs(self, doing: str, a: int, b: int, this: int) -> np.ndarray:
        other, size, words = b if this == a else a, len(self.items), self.asked.words
        one, two = self.things[this], self.things[other]
        x = self.items[this] if this < size else None
        y = self.items[other] if other < size else None
        k = doing + ("L" if this == a else "R") if doing in "-/" else doing
        v, w = self.values[this], self.values[other]
        found = [k, f"{k}th{one}", f"{k}ot{two}", f"{k}tt{one}|{two}",
                 f"{k}q{bool(one) and one in words:d}{bool(two) and two in words:d}",
                 f"{k}e{bool(one):d}{bool(two):d}", f"{k}v{v < 1:d}{w < 1:d}", f"{k}g{v > w:d}",
                 f"{k}R{x is None:d}{y is None:d}"]
        for item, name, p, near, kind, r, l_ in (
                (x, two, "p", "x", "f", "r", "l"), (y, one, "P", "X", "F", "rr", "ll")):
            if item is not None:
                beside = bool(name) and name in (item.top, item.of, *item.before, *item.after)
                found += [f"{k}{p}{item.small}", f"{k}{near}{beside:d}", f"{k}{kind}{item.kind}",
                          *(f"{k}{r}{one_}" for one_ in item.after[1:]),
                          *(f"{k}{l_}{one_}" for one_ in item.before)]
        return ids([f"N{one_}" for one_ in found])

    def may(self) -> np.ndarray:
        """(doing, a, b): all that can be done now."""
        size, last, found = len(self.values), len(self.items) - 1, []
        for a in range(size):
            for b in range(size):
                if a == b:
                    continue
                for n in range(4):
                    if n in {0, 2} and a > b or n == 3 and not self.values[b] or (
                            b == last and n > 1) or a == last and n == 2 or (
                            n == 1 and self.values[a] <= self.values[b]):
                        continue
                    found.append((n, a, b))
        return np.array(found, np.int64).reshape(-1, 3)

    def pair(self, a: int, b: int) -> np.ndarray:
        key = (a, b, self.values[a], self.values[b])
        if key not in self.pairs:
            self.pairs[key] = ids(self._pair(a, b))
        return self.pairs[key]

    def _pair(self, a: int, b: int) -> list[str]:
        size, v, w = len(self.items), self.values[a], self.values[b]
        x = self.items[a] if a < size else None
        y = self.items[b] if b < size else None
        kind = ("N" if x else "R") + ("N" if y else "R")
        thing = f"{bool(self.things[a]) and self.things[a] == self.things[b]:d}"
        doing = f"{bool(self.doings[a] & self.doings[b]):d}"
        found = ["0", f"t{kind}", f"st{thing}{kind}", f"sd{doing}{kind}", f"std{thing}{doing}",
                 f"g{v > w:d}{kind}", f"dv{w != 0 and abs(v / w - round(v / w)) < 1e-6:d}",
                 f"lt{v < 1:d}{w < 1:d}",
                 f"sw{bool(self.who[a]) and self.who[a] == self.who[b]:d}", f"gs{v > w:d}{thing}"]
        if x and y:
            far = f"ds{max(-3, min(3, y.line - x.line))}"
            between = sum((x.line, x.at) < (one.line, one.at) < (y.line, y.at)
                          for one in self.items)
            return [*found, far, f"nb{b - a}", f"{far}st{thing}", f"pp{x.small}|{y.small}",
                    f"tt{x.thing}|{y.thing}", f"dd{x.doing}|{y.doing}",
                    f"x1{bool(x.thing) and x.thing in (y.top, y.of, *y.before, *y.after):d}",
                    f"x2{bool(y.thing) and y.thing in (x.top, x.of, *x.before, *x.after):d}",
                    f"ff{x.kind}{y.kind}", f"bt{between}"]
        found.append(f"la{a == len(self.values) - 1:d}{b == len(self.values) - 1:d}")
        if (item := x or y) is not None:
            this, other = (a, b) if x else (b, a)
            free = [i for i in range(size) if not self.used[i] and self.items[i].kind != "1"]
            made = self.made[other - size].doing
            found += [f"nx{bool(free) and free[0] == this:d}", f"m{item.kind}",
                      f"mt{bool(item.thing) and item.thing == self.things[other]:d}",
                      f"ot{made}", f"mth{item.thing}{made}"]
        return found

    def signs_of_all(self) -> np.ndarray:
        size = len(self.items)
        left = sum(not self.used[i] and self.items[i].kind[0] in "цдс" for i in range(size))
        loose = sum(not n for n in self.used[size:])
        steps, last = len(self.made), self.made[-1].doing if self.made else ""
        return np.concatenate([self.question, ids([
            "0", f"k{min(5, left)}", f"r{min(6, steps)}", f"kr{min(4, left)}{min(4, steps)}",
            f"dn{min(3, loose)}", f"lo{last}", f"kd{min(3, left)}{min(3, loose)}"])])

    def enough(self) -> np.ndarray | None:
        if not self.made:
            return None
        made, value = self.made[-1], self.values[-1]
        return ids(["ST0", f"SX{abs(value - round(value)) < 1e-6:d}", f"SP{value > 0:d}",
                    *(f"S{one}" for one in self._of_made()),
                    *(f"Sq{made.doing}{w}" for w in self.asked.first[:2]),
                    f"Sm{max(self.values[:len(self.items)]) < value:d}"])


def _of_item(one: Item, asked: Asked, same: Counter) -> list[str]:
    """What is seen of a number of the text."""
    found = ["0", f"f{one.kind}"]
    if one.kind == "1":
        return found
    value, words = one.value, asked.words
    near = [*(f"l{len(one.before) - i}{w}" for i, w in enumerate(one.before)),
            *(f"l{w}" for w in one.before), *(f"r{i}{w}" for i, w in enumerate(one.after)),
            *(f"r{w}" for w in one.after)]
    return [*found, f"th{one.thing}", f"dg{one.doing}", f"tp{one.top}", f"pr{one.small}",
            f"of{one.of}", f"pt{one.small}{one.thing}", f"dt{one.doing}{one.thing}",
            f"vc{value < 1:d}{value == int(value):d}",
            f"v{value:g}" if value < 13 else f"vb{int(math.log2(value))}",
            f"sp{one.line == asked.line:d}", f"s{one.line == 0:d}",
            f"qt{bool(one.thing) and one.thing == asked.thing:d}{one.thing in words:d}",
            f"qd{bool(one.doing) and one.doing in words:d}",
            f"qw{bool(one.who) and one.who in words:d}{bool(one.who):d}",
            f"qp{one.top in words:d}", f"c{min(3, same[one.thing])}",
            *([f"W{one.word}"] if one.word else []), *(f"c{w}" for w in one.piece), *near]


# --- what each of it is worth


@dataclass
class Seen:
    """What is seen at a moment, laid out so that it is weighed at once."""

    ways: np.ndarray
    pair_of: np.ndarray
    each: np.ndarray
    each_from: np.ndarray
    each_less: np.ndarray
    used: np.ndarray
    pairs: np.ndarray
    pairs_from: np.ndarray
    pairs_less: np.ndarray
    all: np.ndarray
    enough: np.ndarray | None

    @classmethod
    def at(cls, here: Moment) -> Seen:
        def flat(rows: list[np.ndarray]):
            if not rows:
                return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
            sizes = np.array([len(row) for row in rows])
            return np.concatenate(rows), np.append(0, np.cumsum(sizes)[:-1]), sizes ** -0.5

        ways = here.may()
        two = sorted({(a, b) for _, a, b in ways.tolist()})
        which = {pair: i for i, pair in enumerate(two)}
        size = len(here.values)
        return cls(ways, np.array([which[a, b] for _, a, b in ways.tolist()], np.int64),
                   *flat(here.seen), np.array([crc32(
                       f"u{min(2, here.used[i])}{i == size - 1:d}".encode()) % 64
                       for i in range(size)]),
                   *flat([here.pair(a, b) for a, b in two]), here.signs_of_all(), here.enough())


def worth(seen: Seen, book: Book) -> np.ndarray:
    """How much speaks for each way, and last for its being enough."""
    asked = book.asked[:, seen.all].sum(1) * len(seen.all) ** -0.5
    found = np.zeros(0)
    if len(seen.ways):
        each = np.add.reduceat(book.unary[:, seen.each], seen.each_from, axis=1) * (
            seen.each_less) + book.used[:, seen.used]
        pairs = np.add.reduceat(book.pair[:, seen.pairs], seen.pairs_from, axis=1) * (
            seen.pairs_less)
        doing, a, b = seen.ways.T
        found = each[doing * 2, a] + each[doing * 2 + 1, b] + pairs[doing, seen.pair_of] + (
            asked[doing])
    stop = -1e9 if seen.enough is None else book.enough[seen.enough].sum() * len(
        seen.enough) ** -0.5 + asked[4]
    return np.append(found, stop)


def _logs(found: np.ndarray) -> np.ndarray:
    found = found - found.max()
    return found - math.log(np.exp(found).sum())


def ways_to_the_end(start: Moment, book: Book, wide: int = WIDE):
    """(how likely, the moment it was enough) for each way that is tried."""
    from debilgi.language import reading_budget

    here, ends = [(0.0, start)], []
    for _ in range(LONG + 1):
        reading_budget.check()
        after = []
        for so_far, moment in here:
            seen = Seen.at(moment)
            found = _logs(worth(seen, book))
            if seen.enough is not None:
                ends.append((so_far + found[-1], moment))
            for i in np.argsort(-found[:-1], kind="stable")[:wide]:
                after.append((so_far + found[i], moment, seen.ways[i].tolist()))
        after.sort(key=lambda one: -one[0])
        here, met = [], set()
        for so_far, moment, (doing, a, b) in after:
            value = reckon(DOINGS[doing], moment.values[a], moment.values[b])
            key = (tuple(sorted(round(v, 4) for v in [*moment.values, value])), round(value, 4))
            if key in met:
                continue  # (the same come to in another order)
            met.add(key)
            here.append((so_far, moment.after(DOINGS[doing], a, b, book)))
            if len(here) >= wide:
                break
    return ends


@dataclass(frozen=True)
class Reckoned:
    value: float
    trust: float
    steps: tuple[tuple[float, str, float, float], ...]

    @property
    def text(self) -> str:
        """«39 (18 : 2 = 9, 9 + 30 = 39)»: what came out, and how."""
        signs = {"*": "·", "/": ":", "-": "−", "+": "+"}
        way = ", ".join(f"{shown(a)} {signs[o]} {shown(b)} = {shown(c)}"
                        for a, o, b, c in self.steps)
        return f"{shown(self.value)} ({way})"


def shown(value: float) -> str:
    return f"{round(value, 2):.10g}".replace(".", ",") if abs(value) < 1e10 else f"{value:.4g}"


def _way_of(moment: Moment) -> tuple[tuple[float, str, float, float], ...]:
    """Only those steps that the last one stands on."""
    size, needed, open_ = len(moment.items), set(), [len(moment.values) - 1]
    while open_:
        if (i := open_.pop() - size) >= 0 and i not in needed:
            needed.add(i)
            open_ += [moment.made[i].a, moment.made[i].b]
    return tuple((moment.values[one.a], one.doing, moment.values[one.b], moment.values[size + i])
                 for i, one in enumerate(moment.made) if i in needed)


def solved(lines: Sequence[Told], book: Book) -> Reckoned | None:
    start = Moment.of(lines, book.words)
    if not 3 <= len(start.items) <= _MOST_NUMBERS + 1:
        return None
    ends = ways_to_the_end(start, book)
    if not ends:
        return None
    sums, best = defaultdict(float), {}
    for likely, moment in ends:
        value = round(moment.values[-1], 4)
        sums[value] += math.exp(likely)
        if value not in best or likely > best[value][0]:
            best[value] = (likely, moment)
    value = max(sums, key=sums.__getitem__)
    sure = sums[value] / sum(sums.values())
    right = book.trust[min(len(book.trust) - 1, int(sure * len(book.trust)))]
    return Reckoned(best[value][1].values[-1], float(right), _way_of(best[value][1]))


# --- is it his to answer?


def mine_signs(told: str, question: str) -> np.ndarray:
    words = [_known(one)[0] for one in re.findall(r"[а-яё]+", question.lower())]
    many = re.findall(r"\d+(?:[.,]\d+)?", f"{told} {question}")
    size = len(re.findall(r"[а-яё]+", told.lower()))
    years = sum(1000 <= float(one.replace(",", ".")) < 2100 for one in many)
    return ids(["G0", *(f"Gq{w}" for w in words),
                *(f"G2{a}{b}" for a, b in zip(words, words[1:], strict=False)),
                f"Gn{min(8, len(many))}", f"Gl{min(8, size // 20)}",
                f"Gd{min(6, int(20 * len(many) / (size + 5)))}", f"Gy{min(3, years)}"])


def to_be_reckoned(told: str, question: str, book: Book) -> bool:
    """Is it to be reckoned, or does it stand in the text? Learnt from what people ask of each."""
    return bool(book.mine[mine_signs(told, question)].sum() > 0)


@lru_cache(maxsize=64)
def _task(question: str, texts: tuple[str, ...]) -> tuple[Told, ...]:
    known = book()
    if known is None or not (lines := sentences(question)):
        return ()
    at = asked_of(lines).line
    before = " ".join(one.text for i, one in enumerate(lines) if i != at)
    if len(numbers(lines, known.words)) < 2:
        # (the message only asks: what it is of was told last)
        told = [text for text in texts if not text.rstrip().endswith("?")]
        before = " ".join([*told[-_TOLD_LAST:], before]).strip()
        lines = sentences(f"{before} {lines[at].text}")
    if len(lines) > _MOST_LINES or len(numbers(lines, known.words)) < 2:
        return ()
    asked = lines[asked_of(lines).line].text
    return lines if to_be_reckoned(before, asked, known) else ()


def is_task(question: str, texts: Sequence[str]) -> bool:
    """What is asked is to be reckoned of what is told here, or was told last."""
    return bool(_task(question, tuple(texts)))


def answered(question: str, texts: Sequence[str]) -> Reckoned | None:
    """What comes out of the task that is told in the message, or was told before it."""
    lines, known = _task(question, tuple(texts)), book()
    return solved(lines, known) if lines and known is not None else None


__all__ = ["Book", "Moment", "Reckoned", "answered", "book", "is_task", "sentences", "solved",
           "to_be_reckoned"]
