"""Reading it was taught by examples, not by rules (``DEBILGI_THOUGHT_BOARD``).

A question throws rays on every word of the lines it may be about: what stands beside the word, how
it looks, how far it is from what the question names, which part it has in which event. How much a
ray is worth was learnt from questions people asked about texts and where they saw the answer
(``scripts/offline/reader_book.py``): a ray that pulled to the answer grew, one that pulled past it
faded. No ray knows a language: which words ask, which endings and forms answer them is counted.

There are two readers with different eyes, so that one can witness for the other: ``beside`` sees
only the letters and the neighbours, ``parts`` only what the line was taken apart into, even where
no thought came whole out of it. Where an answer ends is learnt too.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

WORD = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")
EYES = ("beside", "parts")
_NAMES = {"Name", "Surn", "Patr", "Geox", "Orgn"}
_KEPT = _NAMES | {"anim", "NUMR", "PRTS", "PRTF", "INFN"}
_BREAKS = ",;:()—–-"
_RATE = 0.12
_OFTEN, _OFTENER = 0.0004, 4
_ALONE, _FEW = 0.5, 3  # so much of its questions a word that asks is alone in, and at least so many
_WIDER = 1.5  # an answer so many times longer than others is a long one
_ENOUGH = 20  # so many answers tell how long they mostly are
_OFFERS = 0.3  # so much worth a word beside the answer has when it offers one


@lru_cache(maxsize=65536)
def bare(word: str) -> str:
    """The letters without what may be left off them in writing: «чёрный» is «черный»."""
    return word if word.isascii() else "".join(
        sign for sign in unicodedata.normalize("NFKD", word) if not unicodedata.combining(sign))


def dotted(words) -> frozenset[str]:
    """The words, and as they are written with the dots people may leave off («чем», «чём»)."""
    return frozenset(words) | {w[:i] + "ё" + w[i + 1:] for w in words
                               for i, sign in enumerate(w) if sign == "е"}


def near(a: str, b: str) -> bool:
    """One word in two forms, as far as letters tell: they begin alike."""
    a, b = bare(a), bare(b)
    same = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        same += 1
    return a == b or same >= 4 and same >= 0.6 * max(len(a), len(b))


@dataclass(frozen=True, slots=True)
class Seen:
    """A line as the readers see it: its words, where they stand, and what each is in it."""
    text: str
    words: tuple[str, ...]
    low: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    parts: tuple[tuple | None, ...]  # (role, part of speech, case, marks)
    event: tuple[int, ...]           # which doing of the line the word belongs to
    doings: tuple[int, ...]

    def says(self, at: int) -> bool:
        return self.words[at][0].isalnum()


@lru_cache(maxsize=2048)
def seen(text: str) -> Seen:
    found = list(WORD.finditer(text))
    words = tuple(m.group() for m in found)
    parts = _parts(text, [m.span() for m in found])
    doings = tuple(i for i, p in enumerate(parts) if p and (
        p[1] == "verb" or p[1] == "participle" and "PRTS" in p[3]))
    # what lies between two doings is parted at the last mark or joining word before the second
    cuts = {max(between) for a, b in zip(doings, doings[1:], strict=False) if (between := [
        i for i in range(a + 1, b) if not words[i][0].isalnum()
        or parts[i] and parts[i][1] == "conjunction"])}
    event, now = [], 0
    for i in range(len(words)):
        event.append(now)
        now += i in cuts
    return Seen(text, words, tuple(w.casefold() for w in words), tuple(m.span() for m in found),
                parts, tuple(event), doings)


def _parts(text, spans):
    from debilgi.language.structured_utterance import analyze_structured_utterance
    from debilgi.language.tokenizer import exact_token_spans

    tokens = analyze_structured_utterance(text, whole=True).tokens
    places = exact_token_spans(text, tuple(t.surface for t in tokens))
    if places is None:
        return (None,) * len(spans)
    at = {}
    for token, (a, b) in zip(tokens, places, strict=True):
        told = (token.semantic_role, token.part_of_speech,
                dict(token.grammatical_features).get("case"),
                tuple(sorted(_KEPT & set(token.grammemes))))
        at.update(dict.fromkeys(range(a, b), told))
    return tuple(at.get(a) for a, _ in spans)


def _step(d: int, steps: tuple[int, ...]) -> int:
    return (1 if d > 0 else -1) * next((n for n, s in enumerate(steps, 1) if abs(d) < s),
                                       len(steps) + 1)


@dataclass
class Reader:
    """What the rays are worth to one pair of eyes."""
    eyes: str
    worth: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    asked: Counter = field(default_factory=Counter)  # how often questions say a word
    questions: int = 0
    asks: frozenset[str] = frozenset()  # words that ask, as ``asking`` found them

    def rays(self, question: Seen, lines: list[Seen]) -> dict[tuple[int, int], dict[str, float]]:
        words = [w for i, w in enumerate(question.low) if question.says(i)]
        if not words:
            return {}
        # the one that asks: questions say «в» oftener than «когда», and yet «в» asks nothing
        first = max(range(len(words)), key=lambda i: (
            words[i] in self.asks, 0 if words[i] in self.asks else self.asked[words[i]]))
        usual = sorted(words, key=lambda w: (w not in self.asks, -self.asked[w]))[:6]
        # beside which words the question says it («хлеб или молоко?»): what that means is learnt
        said = [(w, _beside(question.low, i, -1), _beside(question.low, i, 1))
                for i, w in enumerate(question.low) if question.says(i)]
        held = _held(words, lines)
        order = sorted(range(len(lines)), key=lambda k: -held[k])
        out = {}
        for k, line in enumerate(lines):
            shared = [f"line|held|{min(5, int(6 * held[k]))}",
                      f"line|place|{min(3, order.index(k))}"]
            look = (self._beside if self.eyes == "beside" else self._parts)(
                question, words, first, usual, line)
            for n in range(len(line.words)):
                if not line.says(n):
                    continue
                ray = dict.fromkeys(shared, 2.0)
                there = [(b, a) for w, b, a in said if near(w, line.low[n])]
                ray["*|said" if there else "*|new"] = 1.0
                for before, after in there:
                    ray[f"*|said after|{before}"] = ray[f"*|said before|{after}"] = 2.0
                for name, value in look(n):
                    ray[name] = ray.get(name, 0.0) + value
                out[k, n] = ray
        return out

    def _beside(self, question, words, first, usual, line):
        low, size = line.low, len(line.low)
        worth = [max((math.log((self.questions + 2) / (self.asked[w] + 1)) for w in words
                      if near(w, y)), default=0.0) for y in low]
        whole = sum(worth) or 1.0
        breaks = [0]
        for y in low:
            breaks.append(breaks[-1] + (y in _BREAKS))
        often = max(2, 0.05 * (self.questions + 1))
        things = [w for w in words[first + 1:] + words[:first]
                  if self.asked[w] < often or len(w) > 4][:6]
        where = defaultdict(list)
        for o, w in enumerate(things):
            where[min(o, 3)] += [j for j, y in enumerate(low) if near(w, y)]
        kind = ["d" if w[0].isdigit() else "B" if w[0].isupper() else "s" for w in line.words]

        def look(n):
            view = (f"end|{low[n][-2:]}", f"before|{low[n - 1] if n else '^'}",
                    f"after|{low[n + 1] if n + 1 < size else '$'}",
                    f"kind|{kind[n] if n or kind[n] != 'B' else 's'}",
                    f"size|{min(len(low[n]), 8) // 2}")
            for a in (*usual, "*"):
                for v in view:
                    yield f"{a}|{v}", 1.0
            for j, v in enumerate(worth):
                if v and j != n:
                    far = (1 if n > j else -1) * min(6, 1 + int(math.log2(abs(n - j))))
                    cut = min(2, sum(y in _BREAKS for y in low[min(n, j):max(n, j)]))
                    for a in (*usual[:2], "*"):
                        yield f"{a}|through|{far}|{cut}", v / whole
            for o, places in where.items():
                j = min(places, key=lambda j: abs(j - n), default=n)
                if j == n:
                    continue
                far, cut = _step(n - j, (2, 3, 4, 7, 13)), min(2, abs(breaks[n] - breaks[j]))
                v = 1.0 if o else 1.5
                yield f"*|thing|{o}|{far}|{cut}", v
                yield f"{words[first]}|thing|{o}|{far}", v
                if kind[n] != "s":
                    rival = kind[n] in kind[min(n, j) + 1:max(n, j)]
                    yield f"*|nearest|{min(o, 1)}|{kind[n]}|{rival}", v
        return look

    def _parts(self, question, words, first, usual, line):
        ask = words[first]
        at = [i for i in range(len(question.words)) if question.says(i)][first]
        own = question.parts[at]
        beside = next((p for p in question.parts[at + 1:at + 3] if p), None)
        sort = f"{ask}+{beside[1] if beside else ''}"
        weight = Counter()  # how much of who and what the question names each doing has
        for i, w in enumerate(words):
            if i != first and (len(w) > 3 or w[0].isdigit()):
                for e in {line.event[j] for j, y in enumerate(line.low) if near(w, y)}:
                    weight[e] += 1 / (1 + 0.3 * self.asked[w])
        most = max(weight.values(), default=0.0)
        same = {line.event[j] for i in question.doings for j in line.doings
                if near(question.low[i], line.low[j])}

        def look(n):
            e, part = line.event[n], line.parts[n]
            if part:
                role, speech, case, marks = part
                yield f"{ask}|role|{role}", 1.0
                yield f"{ask}|form|{speech}|{case}", 1.5
                yield f"{sort}|{speech}|{bool(_NAMES & set(marks))}", 1.0
                for mark in marks:
                    yield f"{ask}|mark|{mark}", 1.0
                if own:
                    yield f"*|as asked|{own[2] == case}|{own[0] == role}", 1.0
                if e in same:
                    yield f"{ask}|of the doing|{role}|{case}", 1.5
            yield f"*|event|{int(4 * weight[e] / most) if most else 0}", 2.0
            yield f"*|same doing|{e in same}|{bool(same)}", 1.5
            doing = next((j for j in line.doings if line.event[j] == e), None)
            if doing is not None:
                yield f"*|to the doing|{n < doing}|{min(abs(n - doing), 4)}", 1.0
        return look

    def marks(self, question: Seen, lines: list[Seen]) -> dict[tuple[int, int], float]:
        get = self.worth.get
        return {at: sum(get(name, 0.0) * v for name, v in ray.items())
                for at, ray in self.rays(question, lines).items()}


def _beside(low, i: int, way: int) -> str:
    """The word next to this one, past the others of its row («хлеб, молоко или сыр»: «или»)."""
    i += way
    while 0 <= i < len(low) and low[i] == ",":
        i += 2 * way
    return low[i] if 0 <= i < len(low) else "$"


def _held(words, lines):
    """How much of what the question names stands in each line; what few lines have weighs more."""
    held = [0.0] * len(lines)
    whole = 0.0
    for w in set(words):
        there = [k for k, line in enumerate(lines) if any(near(w, y) for y in line.low)]
        if there:
            v = math.log((len(lines) + 1) / len(there))
            whole += v
            for k in there:
                held[k] += v
    return [h / whole if whole else 0.0 for h in held]


@dataclass
class Edge:
    """Whether two words that stand together are one piece of an answer to what is asked."""
    worth: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    asks: frozenset[str] = frozenset()  # (words that ask)

    def asked(self, question: Seen) -> tuple[str, str]:
        """The word that asks and the one after it: «сколько лет», «кто»."""
        at = next((i for i, w in enumerate(question.low) if w in self.asks), None)
        return ("", "") if at is None else (
            question.low[at].replace("ё", "е"), "".join(question.low[at + 1:at + 2]))

    @staticmethod
    def rays(line: Seen, i: int, asked: tuple[str, str]):
        def of(j):
            return line.parts[j][1:3] if line.parts[j] else (
                ("?",) if line.says(j) else (line.words[j],))
        a, b = of(i), of(i + 1)
        up = [line.words[j][0].isupper() for j in (i, i + 1)]
        shape = ("0", f"pair|{a[0]}|{b[0]}", f"forms|{a}|{b}", f"left|{a}", f"right|{b}",
                 f"same|{len(a) == len(b) == 2 and a[1] == b[1]}", f"up|{up}")
        return *shape, f"number|{line.words[i][0].isdigit()}|{b}", f"word|{line.low[i]}", (
            f"next|{line.low[i + 1]}"), f"event|{line.event[i] == line.event[i + 1]}", *(
            f"{asked[0]}|{name}" for name in shape), f"{asked[0]} {asked[1]}|{shape[1]}"

    def mark(self, line, i, asked):
        return sum(self.worth.get(name, 0.0) for name in self.rays(line, i, asked))

    def grown(self, line: Seen, n: int, question: Seen) -> tuple[int, int]:
        a = b = n
        asked = self.asked(question)
        while b + 1 < len(line.words) and self.mark(line, b, asked) > 0:
            b += 1
        while a > 0 and self.mark(line, a - 1, asked) > 0:
            a -= 1
        while b > n and not line.says(b):
            b -= 1
        while a < n and not line.says(a):
            a += 1
        return line.spans[a][0], line.spans[b][1]

    def grown_from(self, text: str, span: tuple[int, int], question: str) -> tuple[int, int]:
        line = seen(text)
        return self.grown(line, next(i for i, (_, end) in enumerate(line.spans) if end > span[0]),
                          seen(question))


@dataclass
class Book:
    readers: dict[str, Reader]
    edge: Edge
    # who agreed on an answer → (how often that was right, of how many)
    trust: dict[str, tuple[int, int]] = field(default_factory=dict)
    # how far ahead of the next piece a reader is when it is surer than mostly
    sure: dict[str, float] = field(default_factory=dict)
    # words that ask: questions say them, or begin with them, far oftener than what is told does
    asks: frozenset[str] = frozenset()
    # a word that asks → how many words people answered it in; "" for any question
    usual: dict[str, float] = field(default_factory=dict)
    # what is seen of a whole piece → how much it speaks for it; how sure → how often right
    whole: dict[str, float] = field(default_factory=dict)
    whole_trust: list[tuple[float, float]] = field(default_factory=list)
    # what is seen of the best piece → how much it speaks for an answer being there at all
    there: dict[str, float] = field(default_factory=dict)
    # two things seen of one piece at once → how much they say beyond what each says alone
    both: dict[str, float] = field(default_factory=dict)
    # its readers were taught to start from the word that asks, not from the most usual one
    from_asks: bool = False

    def __post_init__(self):
        if self.from_asks:
            for reader in self.readers.values():
                reader.asks = self.asks

    def asks_for_more(self, question: str) -> bool:
        """People answer such a question at length («почему»), not in two words («когда»)."""
        asked = self.edge.asked(seen(question))[0]
        return bool(asked) and self.usual.get(asked, 0.0) >= _WIDER * self.usual.get("", math.inf)

    def asks_unmarked(self, text: str) -> bool:
        """«когда построили мост», as people write it: it opens with a word that asks, past one
        small word («в каком году»), and nothing closes it. «Когда я пришёл, было темно.» does not
        ask, and «когда я пришёл было темно» cannot be told apart by this."""
        said = seen(text.strip())
        opens = [w for w in said.low[:2] if w.isalpha()]
        return bool(opens) and said.words[-1] not in {".", "!", "?", "…"} and (
            opens[0] in self.asks or opens[-1] in self.asks and bool(
                said.parts[0]) and said.parts[0][1] == "preposition")

    def wants_a_piece(self, question: str) -> bool:
        """It has a word that asks, or one beside which answers were found to stand («или»)."""
        low = seen(question).low
        return not self.asks.isdisjoint(low) or any(all(r.worth.get(
            f"*|said {side}|{w}", 0.0) > _OFFERS for side in ("after", "before")
            for r in self.readers.values()) for w in low)

    def offers(self, question: str, texts: list[str]):
        """(who, which line, the piece of it, how sure) by each reader."""
        asked, lines = seen(question), [seen(t) for t in texts]
        for eyes, reader in self.readers.items():
            marks = reader.marks(asked, lines)
            if not marks:
                continue
            k, n = max(marks, key=marks.__getitem__)
            a, b = self.edge.grown(lines[k], n, asked)
            rest = max((m for (j, i), m in marks.items() if j != k
                        or not a <= lines[k].spans[i][0] < b), default=0.0)
            spread = math.sqrt(sum((m - marks[k, n]) ** 2 for m in marks.values()) / len(marks))
            yield eyes, k, (a, b), (marks[k, n] - rest) / spread if spread else 0.0

    def write(self, path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as out:
            json.dump({"readers": {e: [r.questions, r.asked, r.worth]
                                   for e, r in self.readers.items()},
                       "edge": self.edge.worth, "trust": self.trust, "sure": self.sure,
                       "asks": sorted(w for w in self.asks if "ё" not in w), "usual": self.usual,
                       "whole": self.whole, "whole_trust": self.whole_trust,
                       "there": self.there, "both": self.both,
                       "from_asks": self.from_asks},
                      out, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@lru_cache(maxsize=2)
def _read(path) -> Book:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        told = json.load(source)
    return Book({e: Reader(e, worth, Counter(asked), n)
                 for e, (n, asked, worth) in told["readers"].items()},
                Edge(told["edge"], dotted(told["asks"])),
                {who: tuple(n) for who, n in told["trust"].items()}, told["sure"],
                dotted(told["asks"]), told.get("usual", {}), told.get("whole", {}),
                told.get("whole_trust", []), told.get("there", {}), told.get("both", {}),
                told.get("from_asks", False))


def book() -> Book | None:
    from debilgi.language.distributional import ready_book

    path = ready_book("book.reader.json.gz")
    return _read(path) if path.exists() else None


class Taught:
    """Learning by examples: (question, lines, {(line, word) of the answer})."""

    def __init__(self, eyes: str, asks: frozenset[str] = frozenset()):
        self.reader = Reader(eyes, asks=asks)
        self._sum: dict[str, float] = defaultdict(float)
        self._pulled: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self._time = 0

    def _worth(self, name, w):
        # a ray that pulls to the answer as often as past it is worth nothing yet
        to, past = self._pulled.get(name, (0.0, 0.0))
        return w * abs(to - past) / (to + past + 2) if w * (to - past) > 0 else 0.0

    def see(self, question: Seen, lines: list[Seen], answer: set[tuple[int, int]]) -> None:
        self._time += 1
        rays, get = self.reader.rays(question, lines), self.reader.worth.get
        marks = {at: sum(self._worth(name, get(name, 0.0)) * v for name, v in ray.items())
                 for at, ray in rays.items()}
        right = [at for at in marks if at in answer]
        wrong = [at for at in marks if at not in answer]
        if right and wrong:
            good, bad = max(right, key=marks.get), max(wrong, key=marks.get)
            for side, one, other in ((0, good, bad), (1, bad, good)):
                for name, v in rays[one].items():
                    if name not in rays[other]:
                        self._pulled[name][side] += v
            if marks[good] < marks[bad] + 1:
                for sign, at in ((_RATE, good), (-_RATE, bad)):
                    for name, v in rays[at].items():
                        self.reader.worth[name] += sign * v
                        self._sum[name] += self._time * sign * v
        self.reader.asked.update(set(question.low))
        self.reader.questions += 1

    def done(self, least: float = 0.0) -> Reader:
        """What was learnt, evened out over the whole time of learning."""
        worth = {}
        for name, w in self.reader.worth.items():
            w = self._worth(name, w - self._sum[name] / max(1, self._time))
            if abs(w) > least:
                worth[name] = round(w, 4)
        return Reader(self.reader.eyes, worth, self.reader.asked, self.reader.questions,
                      self.reader.asks)


def asking(questions: list[Seen], lines: list[Seen]) -> frozenset[str]:
    """Words that ask: questions say them far oftener than lines do, and it is by them alone that
    the question asks. «Родился» and «2019» are often in questions too, but «когда» or «какой»
    stands there beside them and explains them; what is explained is left out."""
    may = set()
    for first in (True, False):
        asked, told = (Counter(w for one in some for w in set(one.low[:1] if first else one.low))
                       for some in (questions, lines))
        may |= {w for w, n in asked.items() if w[0].isalnum() and n >= _OFTEN * len(questions)
                and n / len(questions) >= _OFTENER * (told[w] + 1) / len(lines)}
    left = [may.intersection(one.low) for one in questions]
    whole = Counter(w for one in left for w in one)
    found = set()
    while alone := Counter(w for one in left for w in one):
        word, n = min(alone.items(), key=lambda one: (-one[1], one[0]))
        if n < _FEW:
            break
        if n >= _ALONE * whole[word]:
            found.add(word)
            left = [one for one in left if word not in one]
        else:
            left = [one - {word} for one in left]
    return frozenset(found)


def usual_length(examples, asks: frozenset[str]) -> dict[str, float]:
    """How many words an answer has, by the word that asks, from what ``taught_edge`` is given."""
    said = defaultdict(list)
    for question, _, answer in examples:
        for name in {"", Edge({}, asks).asked(question)[0]}:
            said[name].append(max(answer) - min(answer) + 1)
    return {name: round(sum(n) / len(n), 2) for name, n in said.items() if len(n) >= _ENOUGH}


def taught_edge(examples, asks: frozenset[str] = frozenset(), times: int = 3) -> Edge:
    """Where an answer goes on and where it stops, from (question, line, words of the answer)."""
    worth, total, now = defaultdict(float), defaultdict(float), 0
    for _ in range(times):
        for question, line, answer in examples:
            asked = Edge({}, asks).asked(question)
            a, b = min(answer), max(answer)
            for i in range(max(0, a - 1), min(b + 1, len(line.words) - 1)):
                now, y = now + 1, 1 if a <= i < b else -1
                rays = Edge.rays(line, i, asked)
                if y * sum(worth.get(name, 0.0) for name in rays) < 1:
                    for name in rays:
                        worth[name] += 0.1 * y
                        total[name] += 0.1 * y * now
    return Edge({name: round(w - total[name] / max(1, now), 4) for name, w in worth.items()}, asks)


__all__ = ["Book", "Edge", "Reader", "Seen", "Taught", "asking", "book", "bare", "near", "seen",
           "taught_edge", "usual_length"]
