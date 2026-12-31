"""How people really write and use words, learned from their lines (``DEBILGI_THOUGHT_HEARD``).

The dictionary knows «ток» as electricity and does not know «тож» at all. Whoever has read enough
talk knows better, and from the talk alone. Three things are learned here, none from a list:

* the company a word keeps (which words stand right before and after it) puts it among words used
  the same way. A form that keeps the company of a longer or near-spelled word is that word written
  short («тож» is «тоже», «любиш» is «любишь»); one that keeps the company of small words is never
  a thing, whatever the dictionary says of it («походу», «нахер»);
* how often a form is met tells an odd word from a slip of the finger;
* which kinds and cases follow each other. A form with several readings gets each of them weighed by
  its neighbours in the line. The weights start from words with one reading and are settled on all
  the lines (Baum-Welch over a first-order chain); the readings themselves come from the dictionary.

It is counting, not a neural network, and no marked-up text is used. What is learned is a book
(``book.forms.json.gz`` beside the other learned files); without it nothing here does anything.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*|[.,!?;:()—–-]+")
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_START, _END = "^", "$"

MIN_MET = 6          # a word met less often has no company to speak of
KEPT_MET = 20        # …and so often to be one that words met later are set beside
CONTEXTS = 1200      # the most frequent words, whose nearness is counted
RANK = 120
NEIGHBOURS = 25
SAME_USE = 0.55      # cosine of a form and the word it is written for
CLOSEST, CLOSE = 3, 0.4  # …or one of the nearest of all, if not quite so near
SMALL_NEW = 0.4      # share of small words in the company of a form no dictionary has
SMALL_KNOWN = 0.6    # the same for a word the dictionary takes for a thing
OWN_SHARE = 0.33     # above this share the dictionary's kind for a word stands
LEXICAL = 400        # frequent small words that are a kind of their own
ROUNDS = 3


def form_key(word: str) -> str:
    return word.casefold().replace("ё", "е")


def line_tokens(line: str) -> list[str]:
    """Words, marks by what they do, and figures all alike."""
    found = []
    for token in _TOKEN.findall(form_key(line)):
        first = token[0]
        found.append("," if first in ",;:-—–" else "?" if "?" in token else "." if first in ".!"
                     else "(" if first in "()" else "#" if first.isdigit() else token)
    return found


# --- kinds of readings ------------------------------------------------------------------------

_SMALL = {"preposition": "R", "conjunction": "J", "particle": "L", "interjection": "E",
          "predicate": "D", "adverb": "F", "gerund": "G"}


def kind_of(reading) -> str:
    """One word's reading as the chain sees it: part of speech with what agrees or governs."""
    part, marks = reading.part_of_speech, reading.grammemes
    shape = "p" if reading.number == "plural" else (reading.gender or "x")[0]
    case = (reading.case or "x")[:3]
    full = shape if case in {"nom", "acc"} else "p" if reading.number == "plural" else "s"
    if part == "noun":
        return f"{'H' if marks & {'Name', 'Surn'} else 'N'}.{case}.{full}"
    if part == "number":
        return f"Q.{case}"
    if part in {"adjective", "participle"}:
        return f"A.{case}.{full}" if reading.case else "C" if "COMP" in marks else f"S.{shape}"
    if part == "verb":
        takes = "t" if "tran" in marks else "i"
        if "impr" in marks:
            return f"M.{takes}"
        if reading.tense is None:
            return f"I.{takes}"
        if reading.tense == "past":
            return f"V.{shape}.{takes}"
        return f"V.{(reading.person or 'x')[0]}{'p' if reading.number == 'plural' else 's'}.{takes}"
    if part == "pronoun":
        return f"P.{case}"
    return _SMALL.get(part, "U")


def _sort(kind: str) -> str:
    """The coarse sort of a kind: a thing, a quality, a doing, a small word."""
    first = kind[0]
    return {"H": "N", "S": "A", "C": "A", "J": "F", "L": "F", "E": "F", "D": "F"}.get(first, first)


_UNKNOWN_AS = {"N": ("N.nom.m", "N.acc.m"), "V": ("V.3s.i", "V.m.i", "V.p.i"),
               "F": ("F", "L", "E"), "A": ("A.nom.m", "S.n"), "M": ("M.i",), "I": ("I.i",)}


# --- the company a word keeps -----------------------------------------------------------------


SIDES = (-1, 1, -2, 2)


@dataclass(frozen=True)
class Company:
    """What is needed to set a word met later beside the words of a book: whose nearness is
    counted, how often each stands anywhere, the main directions, and where the known words are."""

    near: tuple[str, ...]
    usual: np.ndarray
    turned: np.ndarray
    words: tuple[str, ...]
    vectors: np.ndarray

    def of(self, stood: Mapping[tuple[int, str], int]) -> np.ndarray:
        """The vector of a word by what stood so many places from it."""
        column = {w: i for i, w in enumerate(self.near)}
        counts = np.zeros(len(SIDES) * len(self.near), dtype=np.float32)
        for (step, word), times in stood.items():
            if (c := column.get(word)) is not None:
                counts[SIDES.index(step) * len(self.near) + c] += times
        vector = _telling(counts[None], self.usual)[0] @ self.turned
        return vector / (np.linalg.norm(vector) + 1e-9)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as out:
            np.savez_compressed(
                out, near=np.array(self.near), usual=self.usual.astype(np.float32),
                turned=self.turned.astype(np.float16), words=np.array(self.words),
                vectors=np.round(self.vectors * 127).astype(np.int8))
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> Company:
        with np.load(path) as told:
            vectors = told["vectors"].astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
            return cls(tuple(map(str, told["near"])), told["usual"],
                       told["turned"].astype(np.float32), tuple(map(str, told["words"])), vectors)


def _telling(counts: np.ndarray, usual: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        telling = np.log(counts / (counts.sum(1)[:, None] * usual[None] + 1e-12))
    telling[telling < 0] = 0
    return telling


def company(lines: Sequence[Sequence[str]], met: Mapping[str, int]):
    """The words met often enough, a unit vector for each: what stands one and two places
    before and after it, weighed by how telling it is and squeezed to its main directions; and
    the ``Company`` by which words met later can be set beside them."""
    padded = [[_START, *line, _END] for line in lines]
    near = [w for w, _ in Counter({**met, _START: len(lines), _END: len(lines)}).most_common(
        CONTEXTS)]
    column = {w: i for i, w in enumerate(near)}
    words = [w for w, n in met.items() if n >= MIN_MET and w[0].isalpha()]
    row = {w: i for i, w in enumerate(words)}
    counts = np.zeros((len(words), 4 * len(near)), dtype=np.float32)
    for line in padded:
        for i, word in enumerate(line):
            r = row.get(word)
            if r is None:
                continue
            for side, step in enumerate(SIDES):
                if 0 <= i + step < len(line):
                    c = column.get(line[i + step])
                    if c is not None:
                        counts[r, side * len(near) + c] += 1
    if not words:
        return [], counts, None
    by_column = counts.sum(0) ** 0.75
    by_column /= by_column.sum() or 1.0
    telling = _telling(counts, by_column)
    rank = min(RANK, len(words), telling.shape[1])
    draw = np.random.default_rng(0).standard_normal((telling.shape[1], rank + 30))
    basis, _ = np.linalg.qr(telling @ draw.astype(np.float32))
    for _ in range(3):
        basis, _ = np.linalg.qr(telling @ (telling.T @ basis))
    left, size, right = np.linalg.svd(basis.T @ telling, full_matrices=False)
    vectors = (basis @ left)[:, :rank] * np.sqrt(size[:rank])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    turned = right[:rank].T / np.sqrt(np.maximum(size[:rank], 1e-9))
    return words, vectors, Company(tuple(near), by_column, turned, tuple(words), vectors)


def _shortened(short: str, full: str) -> bool:
    letters = iter(full)
    return len(short) < len(full) <= len(short) + 5 and all(c in letters for c in short)


def _apart(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        corner, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            corner, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, corner + (x != y))
    return row[-1]


def spellings(words, vectors, met, sorts: Mapping[str, tuple[frozenset[str], bool]]):
    """``(written for, small, seen)``: the forms that are another word written short or wrong, the
    forms that are no thing though they look like one, and the company of the forms no one lists."""
    single = [i for i, w in enumerate(words) if sorts[w][1] and len(sorts[w][0]) == 1]
    if len(single) < NEIGHBOURS:
        return {}, frozenset(), {}
    written, small, seen = {}, set(), {}
    for i, word in enumerate(words):
        shares, full, is_small = used_as(word, vectors @ vectors[i], single, words, met, sorts)
        if shares is not None:
            seen[word] = shares
        if full is not None:
            written[word] = full
        elif is_small:
            small.add(word)
    return written, frozenset(small), seen


def used_as(word: str, near: np.ndarray, single: Sequence[int], words, met, sorts):
    """(the sorts of words it is used like, if no dictionary has it; the word it is written for;
    whether it is a small word), by how ``near`` each of ``words`` is to it. ``single``: which of
    them are of one sort only."""
    own, listed = sorts[word]
    if listed and not own <= {"N"}:
        return None, None, False
    at = np.asarray(single)
    shares: Counter = Counter()
    for j in at[np.argpartition(-near[at], min(NEIGHBOURS, len(single) - 1))[:NEIGHBOURS + 1]]:
        if words[j] != word:
            shares[next(iter(sorts[words[j]][0]))] += max(float(near[j]), 0.0) ** 3
    total = sum(shares.values()) or 1.0
    shares = Counter({s: n / total for s, n in shares.items()})
    seen = None if listed else {s: round(n, 2) for s, n in shares.items() if n >= 0.15}
    top, share = shares.most_common(1)[0] if shares else (None, 0.0)
    if listed and sum(shares[s] for s in own) > OWN_SHARE:
        return seen, None, False
    full = _written_for(word, listed, near, words, met, sorts)
    if full is not None and top in sorts[full][0]:
        return seen, full, False
    return seen, None, top == "F" and share >= (SMALL_KNOWN if listed else SMALL_NEW) and (
        shares["N"] <= OWN_SHARE)


def _written_for(word, listed, near, words, met, sorts) -> str | None:
    if "-" in word or len(word) < 2:
        return None
    nearest = [j for j in np.argsort(-near)[:NEIGHBOURS + 1] if words[j] != word][:NEIGHBOURS]
    for rank, j in enumerate(nearest):
        full = words[j]
        if near[j] < CLOSE or rank >= CLOSEST and (listed or near[j] < SAME_USE):
            return None
        often = (2 if rank else 1) * met[word]
        if full[0] != word[0] or not sorts[full][1] or met[full] < often or (
                listed or len(word) < 4) and len(full) <= len(word):
            continue
        if _shortened(word, full) or _apart(word, full) <= 1 + (len(word) > 5):
            return full
    return None


# --- the chain --------------------------------------------------------------------------------


# how much likelier (in e's) a line must be with the word than with what it is short for
_CALLS_FOR = 2.0


@dataclass
class Chain:
    kinds: list[str]
    follows: np.ndarray                      # P(kind | kind before)
    worn: dict[str, dict[str, float]]        # word → kind → P(word | kind), ambiguous words only
    lexical: frozenset[str]
    open_kinds: dict[str, float]             # how likely a kind is to bring a word never met
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {k: i for i, k in enumerate(self.kinds)}
        share = np.full(len(self.kinds), 1 / len(self.kinds))
        for _ in range(50):
            share = share @ self.follows
            share[self.index[_START]] += share[self.index[_END]]  # a line follows a line
            share /= share.sum()
        self.share = share                   # how often a kind comes at all


def _named_kinds(word: str, readings, lexical) -> dict[str, float]:
    kinds: dict[str, float] = {}
    for reading in readings:
        kind = kind_of(reading)
        if word in lexical and kind[0] in "PRJLFD":
            kind += "/" + word
        kinds[kind] = kinds.get(kind, 0.0) + max(reading.score or 0.0, 0.01)
    kinds.pop("U", None)
    return kinds


def word_kinds(word: str, lexical, seen: Mapping[str, float] | None = None) -> dict[str, float]:
    """What a word may be: by the dictionary, or, for one it has not, by its ending and company."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if not word[0].isalpha():
        return {word if word in {",", ".", "?", "("} else "Q.x": 1.0}
    readings = DEFAULT_MORPHOLOGY.parse_word(word)
    known = [r for r in readings if r.is_known and r.corrected_form is None]
    kinds = _named_kinds(word, known or readings, lexical)
    if not known:
        for sort, share in (seen or {}).items():
            if sort in _UNKNOWN_AS and not any(_sort(k) == sort for k in kinds):
                kinds.update({k: share for k in _UNKNOWN_AS[sort]})
    return kinds or {"U": 1.0}


def _pass(follows, places, emits):
    """Forward and backward over one line; ``places`` are the kinds each word may have."""
    ahead = [np.ones(1)]
    for i in range(1, len(places)):
        v = (ahead[-1] @ follows[np.ix_(places[i - 1], places[i])]) * emits[i]
        total = v.sum()
        ahead.append(v / total if total > 0 else np.full(len(v), 1 / len(v)))
    back = [np.ones(1)] * len(places)
    for i in range(len(places) - 2, -1, -1):
        v = follows[np.ix_(places[i], places[i + 1])] @ (emits[i + 1] * back[i + 1])
        total = v.sum()
        back[i] = v / total if total > 0 else np.full(len(v), 1 / len(v))
    return ahead, back


def _count(job):
    follows, places_of, emits_of, start, end, lines = job
    size = len(follows)
    moves, met = np.zeros((size, size)), {}
    for line in lines:
        places = [start, *(places_of[w] for w in line), end]
        emits = [np.ones(1), *(emits_of[w] for w in line), np.ones(1)]
        ahead, back = _pass(follows, places, emits)
        for i in range(1, len(places)):
            joint = ahead[i - 1][:, None] * follows[np.ix_(places[i - 1], places[i])] * (
                emits[i] * back[i])[None]
            total = joint.sum()
            if total > 0:
                moves[np.ix_(places[i - 1], places[i])] += joint / total
            if i <= len(line):
                share = ahead[i] * back[i]
                share = share / (share.sum() or 1.0)
                met[line[i - 1]] = met.get(line[i - 1], 0.0) + share
    return moves, met


def settle_chain(lines, met, lexical, seen, *, rounds: int = ROUNDS, workers: int = 1,
                 told=None) -> Chain:
    """Baum-Welch over the lines, each word held to the readings it may have."""
    allowed = {w: word_kinds(w, lexical, seen.get(w)) for w in met}
    kinds = sorted({k for found in allowed.values() for k in found}) + [_START, _END]
    index = {k: i for i, k in enumerate(kinds)}
    places = {w: np.array([index[k] for k in found]) for w, found in allowed.items()}
    emits = {w: np.array(list(found.values())) for w, found in allowed.items()}
    start, end = np.array([index[_START]]), np.array([index[_END]])
    size = len(kinds)
    follows = np.full((size, size), 1 / size)
    plain = [k.split("/")[0] for k in kinds]
    group = np.array([sorted(set(plain)).index(p) for p in plain])
    jobs = [lines[i::workers * 4] for i in range(workers * 4)]
    for turn in range(rounds):
        given = [(follows, places, emits, start, end, part) for part in jobs]
        if workers > 1:
            from multiprocessing import Pool

            with Pool(workers) as pool:
                found = pool.map(_count, given, chunksize=1)
        else:
            found = [_count(job) for job in given]
        moves = sum(f[0] for f in found)
        worn: dict[str, np.ndarray] = {}
        for _, part in found:
            for word, share in part.items():
                worn[word] = worn.get(word, 0.0) + share
        # a kind met rarely before another falls back on all kinds of its sort
        coarse = np.zeros((group.max() + 1, size))
        np.add.at(coarse, group, moves)
        overall = moves.sum(0) + 0.1
        overall /= overall.sum()
        coarse = (coarse + 50 * overall) / (coarse.sum(1, keepdims=True) + 50)
        follows = (moves + 20 * coarse[group]) / (moves.sum(1, keepdims=True) + 20)
        totals = moves.sum(0) + 1
        emits = {w: (worn[w] + 0.05) / totals[places[w]] for w in worn}
        if told is not None:
            told(turn)
    rare: Counter = Counter()
    once = [w for w in worn if met[w] <= 2]
    for word in once:
        for place, value in zip(places[word], emits[word], strict=True):
            rare[kinds[place]] += float(value) / len(places[word])
    return Chain(
        kinds, follows,
        {w: {kinds[p]: float(v) for p, v in zip(places[w], emits[w], strict=True)}
         for w in worn if len(places[w]) > 1 and met[w] > 2},
        frozenset(lexical), {k: v / max(len(once), 1) for k, v in rare.items()})


# --- the book ---------------------------------------------------------------------------------


@dataclass
class HeardForms:
    written_for: dict[str, str] = field(default_factory=dict)
    small: frozenset[str] = frozenset()
    seen: dict[str, dict[str, float]] = field(default_factory=dict)
    odd: frozenset[str] = frozenset()        # words no dictionary has that people do use
    common: frozenset[str] = frozenset()     # words of the dictionary that people do use
    alone: frozenset[str] = frozenset()      # doings people say often, never with another one
    asides: frozenset[str] = frozenset()     # words said on their own, that belong to no clause
    chain: Chain | None = None
    lines: int = 0
    built_at: str = ""
    degrees: frozenset[str] = frozenset()    # words that say how far a quality goes («очень»)
    said: dict[str, int] = field(default_factory=dict)  # how many times a word was said
    said_hardly: int = 0                     # and how many words were said once or twice
    said_as_two: dict[str, int] = field(default_factory=dict)  # «вместе»: how often «в месте»
    # verbs said mostly of no one («пришлось»), and how often so (see ``no_doer``)
    no_ones: dict[str, list[int]] = field(default_factory=dict)
    of_missing: frozenset[str] = frozenset()  # «врача не оказалось»: nobody does it
    holding: frozenset[str] = frozenset()     # words a thought is told after («думать, что …»)
    # what kind of quality it is («цвет»: «серый», «рыжий»), by how people talk (``what_kind``)
    kinds: dict[str, list[str]] = field(default_factory=dict)

    def put_right(self, text: str) -> str:
        """The line with the forms written for another word written in full. A form that is a word
        of its own too («ток», «класс») is left where the line calls for that word: «дерево не
        проводит ток»."""
        def full(match):
            word = match.group()
            other = self.written_for.get(form_key(word))
            if other is None or word.isupper() and len(word) > 1 or self._is_itself(
                    text, len(_WORD.findall(text[:match.start()])), form_key(word), other):
                return word
            return other.capitalize() if word[:1].isupper() else other

        return _WORD.sub(full, text)

    def _is_itself(self, text: str, nth: int, word: str, other: str) -> bool:
        """The words around call for the word as the dictionary has it, clearly more than for
        ``other``, that people mostly mean by it."""
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        chain = self.chain
        if chain is None or not any(
                r.is_known and r.lemma != other for r in DEFAULT_MORPHOLOGY.parse_word(word)):
            return False
        tokens = line_tokens(text)
        met = [i for i, t in enumerate(tokens) if t == word]
        before = sum(form_key(w) == word for w in _WORD.findall(text)[:nth])
        if before >= len(met):
            return False

        def fit(form: str) -> float:
            kinds = [k for k in word_kinds(form, chain.lexical) if k in chain.index]
            if not kinds:
                return -np.inf
            even = 1 / sum(chain.share[chain.index[k]] for k in kinds)
            worn = [self._worn(t) for t in tokens]
            worn[met[before]] = dict.fromkeys(kinds, even)
            at, here, said = np.array([chain.index[_START]]), np.ones(1), 0.0
            for one in (*worn, {_END: 1.0}):
                to = np.array([chain.index[k] for k in one])
                here = (here @ chain.follows[np.ix_(at, to)]) * np.array(list(one.values()))
                said += float(np.log(max(here.sum(), 1e-300)))
                at, here = to, here / (here.sum() or 1.0)
            return said

        return fit(word) - fit(other) > _CALLS_FOR

    def _worn(self, word: str) -> dict[str, float]:
        """How likely each kind is to bring this word."""
        chain = self.chain
        worn = chain.worn.get(word)
        if worn is None:
            kinds = [k for k in word_kinds(word, chain.lexical, self.seen.get(word))
                     if k in chain.index] or ["N.nom.m", "N.acc.m"]
            worn = {k: chain.open_kinds.get(k, 1e-7) for k in kinds if k in chain.index}
        return worn

    def without_asides(self, text: str) -> str:
        """The line without the words at its edges that people say on their own («Петя умный,
        ага»), and without a small word that also looks like whose it is, where nothing before it
        could have an owner («Петя типа умный», «купил типа хлеб», but «нового типа»)."""
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        words = list(_WORD.finditer(text))
        first, last = 0, len(words)
        while last - first > 2 and form_key(words[last - 1].group()) in self.asides:
            last -= 1
        while last - first > 2 and form_key(words[first].group()) in self.asides:
            first += 1
        cut = []
        if first:
            cut.append((0, words[first].start()))
        if last < len(words):
            cut.append((words[last - 1].end(), words[-1].end()))
        for before, word in zip(words[first:last], words[first + 1:last - 1], strict=False):
            readings = [r for r in DEFAULT_MORPHOLOGY.parse_word(word.group().casefold())
                        if not r.grammemes & {"Abbr", "Init"} and len(word.group()) > 1]
            if text[before.end():word.start()].strip(" ,") == "" and any(
                    r.part_of_speech == "particle" for r in readings) and any(
                    r.part_of_speech == "noun" and r.case == "genitive"
                    # (a form of a word: «ли» is a coin that never bends, and asks)
                    and r.lemma != word.group().casefold() for r in readings) and all(
                    "Name" in r.grammemes or r.part_of_speech in _OWNS_NOTHING
                    for r in DEFAULT_MORPHOLOGY.parse_word(before.group().casefold())[:1]):
                after = re.compile(r"\s*,?").match(text, word.end()).end()
                cut.append((before.end(), after))
        for start, end in sorted(cut, reverse=True):
            text = f"{text[:start]} {text[end:].lstrip()}" if start and end < len(text) and (
                text[end:].lstrip()[:1].isalnum()) else text[:start] + text[end:]
        return text.strip()

    def weigh(self, line: str) -> tuple[list[str], list[dict[str, float]]]:
        """The tokens of a line and how likely each kind is for each of them there."""
        tokens = line_tokens(line)
        chain = self.chain
        if chain is None or not tokens:
            return tokens, []
        places, emits = [np.array([chain.index[_START]])], [np.ones(1)]
        for word in tokens:
            worn = self._worn(word)
            places.append(np.array([chain.index[k] for k in worn]))
            emits.append(np.array(list(worn.values())))
        places.append(np.array([chain.index[_END]]))
        emits.append(np.ones(1))
        ahead, back = _pass(chain.follows, places, emits)
        found = []
        for i in range(1, len(tokens) + 1):
            share = ahead[i] * back[i]
            share = share / (share.sum() or 1.0)
            found.append({chain.kinds[p]: float(v)
                          for p, v in zip(places[i], share, strict=True)})
        return tokens, found

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        chain = None
        if self.chain is not None:
            c = self.chain
            base = c.follows.min(1)
            rows = [[[int(j), float(f"{c.follows[i, j]:.3g}")]
                     for j in np.nonzero(c.follows[i] > max(1e-5, 2 * base[i]))[0]]
                    for i in range(len(c.kinds))]
            chain = {"kinds": c.kinds, "follows": rows,
                     "rest": [float(f"{v:.3g}") for v in base],
                     "worn": {w: {k: float(f"{v:.3g}") for k, v in e.items()}
                              for w, e in sorted(c.worn.items())},
                     "lexical": sorted(c.lexical),
                     "open": {k: float(f"{v:.3g}") for k, v in sorted(c.open_kinds.items())}}
        data = {"written_for": dict(sorted(self.written_for.items())), "small": sorted(self.small),
                "seen": dict(sorted(self.seen.items())), "odd": sorted(self.odd),
                "common": sorted(self.common), "alone": sorted(self.alone),
                "asides": sorted(self.asides), "degrees": sorted(self.degrees), "chain": chain,
                "said": dict(sorted(self.said.items())), "said_hardly": self.said_hardly,
                "said_as_two": dict(sorted(self.said_as_two.items())), "no_ones": self.no_ones,
                "of_missing": sorted(self.of_missing), "holding": sorted(self.holding), "kinds": self.kinds,
                "lines": self.lines, "built_at": self.built_at}
        temporary = path.with_name(path.name + ".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, separators=(",", ":"))
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> HeardForms:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            data = json.load(source)
        chain, told = None, data["chain"]
        if told is not None:
            size = len(told["kinds"])
            follows = np.repeat(np.array(told["rest"])[:, None], size, axis=1)
            for i, row in enumerate(told["follows"]):
                for j, value in row:
                    follows[i, j] = value
            chain = Chain(told["kinds"], follows, told["worn"], frozenset(told["lexical"]),
                          told["open"])
        return cls(data["written_for"], frozenset(data["small"]), data["seen"],
                   frozenset(data["odd"]), frozenset(data["common"]),
                   frozenset(data.get("alone", ())), frozenset(data.get("asides", ())),
                   chain, data["lines"], data["built_at"], frozenset(data.get("degrees", ())),
                   data.get("said", {}), data.get("said_hardly", 0),
                   data.get("said_as_two", {}), data.get("no_ones", {}),
                   frozenset(data.get("of_missing", ())), frozenset(data.get("holding", ())),
                   data.get("kinds", {}))


_OFTEN, _HARDLY = 40, 0.006
_OWNS_NOTHING = frozenset({"verb", "adverb", "particle", "conjunction"})


def said_alone(lines: Sequence[Sequence[str]], known) -> frozenset[str]:
    """The doings people say often and hardly ever go on from to another one («видеть»), unlike
    «хотеть» or «начать». What stands between the two is small words only."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    sort: dict[str, tuple[str, str]] = {}
    for word in known:
        first = next((r for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.is_known), None)
        if first is not None:
            sort[word] = ("another" if "INFN" in first.grammemes else first.part_of_speech,
                          first.lemma)
    met, led = Counter(), Counter()
    for line in lines:
        for i, word in enumerate(line):
            part, lemma = sort.get(word, ("", ""))
            if part not in {"verb", "another"}:
                continue
            met[lemma] += 1
            for after in line[i + 1:i + 4]:
                part = sort.get(after, ("", ""))[0]
                if part == "another":
                    led[lemma] += 1
                if part not in {"particle", "adverb", "pronoun"}:
                    break
    return frozenset(w for w, n in met.items() if n >= _OFTEN and led[w] < _HARDLY * n)


_SET_OFF = 0.5


def said_aside(lines: Sequence[Sequence[str]], known) -> frozenset[str]:
    """The small words people set off on both sides more often than not («ага», «блин»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    met, off = Counter(), Counter()
    for line in lines:
        for i, word in enumerate(line):
            met[word] += 1
            off[word] += (not i or not line[i - 1][0].isalpha()) and (
                i + 1 == len(line) or not line[i + 1][0].isalpha())
    found = set()
    for word in known:
        parts = {r.part_of_speech for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.is_known}
        if met[word] >= _OFTEN and off[word] >= _SET_OFF * met[word] and parts <= {
                "interjection", "particle", "noun"} and parts & {"interjection", "particle"}:
            found.add(word)
    return frozenset(found)


def foreign_aside(lines: Sequence[Sequence[str]]) -> frozenset[str]:
    """Words in other letters that name nothing («xd», «lol»): said at an end of a line, and hardly
    ever behind a word that asks for a thing («в steam», «на youtube»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    met, ends, governed = Counter(), Counter(), Counter()
    for line in lines:
        words = [w for w in line if w[0].isalpha()]
        if all(w.isascii() for w in words):
            continue
        for i, word in enumerate(words):
            if word.isascii() and len(word) > 1:
                met[word] += 1
                ends[word] += i in {0, len(words) - 1}
                if i and any(r.part_of_speech == "preposition"
                             for r in DEFAULT_MORPHOLOGY.parse_word(words[i - 1])[:1]):
                    governed[word] += 1
    return frozenset(w for w, n in met.items() if n >= _FEW_FOREIGN
                     and governed[w] * 50 < n and ends[w] >= _SET_OFF * n)


_FEW_FOREIGN = 5


_BESIDE_QUALITY = 0.17


def said_of_quality(lines: Sequence[Sequence[str]], known) -> frozenset[str]:
    """The adverbs that stand right before a quality again and again («очень», «слишком»,
    «менее»): they say how far it goes and nothing of the doing beside them."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def first(word):
        return next((r for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.is_known), None)

    adverbs = {w for w in known if any("ADVB" in r.grammemes for r in (
        DEFAULT_MORPHOLOGY.parse_word(w))) and not any(
        r.part_of_speech == "pronoun" for r in DEFAULT_MORPHOLOGY.parse_word(w))}
    met, beside, quality = Counter(), Counter(), {}
    for line in lines:
        for word, after in zip(line, line[1:], strict=False):
            if word not in adverbs:
                continue
            if after not in quality:
                read = first(after)
                quality[after] = read is not None and bool(
                    {"ADJF", "ADJS"} & read.grammemes) and not (
                        {"Apro", "Anum"} & read.grammemes)
            met[word] += 1
            beside[word] += quality[after]
    return frozenset(w for w in met if met[w] >= _OFTEN and beside[w] >= _BESIDE_QUALITY * met[w])


def _sorts_of(word: str) -> tuple[frozenset[str], bool]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    readings = DEFAULT_MORPHOLOGY.parse_word(word)
    known = [r for r in readings if r.is_known and r.corrected_form is None]
    return frozenset(_sort(kind_of(r)) for r in known or readings), bool(known)


def build(said: Iterable[str], *, chain_lines: int = 200_000, workers: int = 1,
          told=None, keep: Path | None = None) -> HeardForms:
    """Learn a book from lines of talk. Deterministic. ``keep``: where to put the company of the
    known words, so that the book can grow by what is heard later (``own_talk``)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.no_doer import learn as learn_no_ones
    from debilgi.language.no_doer import learn_missing
    from debilgi.language.own_word import learn_holding
    from debilgi.language.what_kind import learn_kinds

    lines = [t[:60] for line in said if (t := line_tokens(line))]
    met = Counter(w for line in lines for w in line)
    words, vectors, all_company = company(lines, met)
    sorts = {w: _sorts_of(w) for w in words}
    if keep is not None and all_company is not None:
        known = [i for i, w in enumerate(words) if sorts[w][1] and met[w] >= KEPT_MET]
        replace(all_company, words=tuple(words[i] for i in known),
                vectors=vectors[known]).save(keep)
    written, small, seen = spellings(words, vectors, met, sorts) if words else ({}, (), {})
    for word in tuple(written):
        # what the reader itself puts right to another word stays as it is («че» is «что»)
        told_by = next((r.corrected_form for r in DEFAULT_MORPHOLOGY.parse_word(word)
                        if r.is_known), None)
        if told_by not in {None, written[word]}:
            del written[word]
    random.Random(0).shuffle(lines)
    chosen = lines[:chain_lines]
    counted = Counter(w for line in chosen for w in line)
    lexical = frozenset(w for w, _ in counted.most_common(LEXICAL))
    chain = settle_chain(chosen, counted, lexical, seen, workers=workers, told=told)
    return HeardForms(written, frozenset(small), seen,
                      frozenset(w for w in words if not sorts[w][1]),
                      frozenset(w for w in words if sorts[w][1]),
                      said_alone(lines, {w for w in words if sorts[w][1]}),
                      said_aside(lines, {w for w in words if sorts[w][1]}) | foreign_aside(lines),
                      chain, len(lines),
                      datetime.now(UTC).isoformat(),
                      said_of_quality(lines, {w for w in words if sorts[w][1]}),
                      *counts(lines, met), learn_no_ones(lines),
                      frozenset(learn_missing(lines)), frozenset(learn_holding(lines)),
                      learn_kinds(lines))


def counts(lines: Sequence[Sequence[str]], met: Mapping[str, int]):
    """How often each word was said, how many words too seldom to be told one by one, and how often
    what is also one word was said as two."""
    words = {w: n for w, n in met.items() if w[0].isalpha()}
    often = {w: n for w, n in words.items() if n > 2}
    as_two = Counter(a + b for line in lines for a, b in pairwise(line)
                     if a[0].isalpha() and b[0].isalpha() and a + b in often)
    return often, len(words) - len(often), dict(as_two)


# --- where the book lives ---------------------------------------------------------------------


def book_path() -> Path:
    from debilgi.language.distributional import ready_book

    return ready_book("book.forms.json.gz")


def company_path() -> Path:
    """The company of the book's known words, beside it; only the night reads it."""
    return book_path().with_name("book.company.npz")


@lru_cache(maxsize=2)
def _loaded(path: str, stamp: int) -> HeardForms | None:
    try:
        return HeardForms.load(Path(path))
    except (OSError, ValueError, KeyError, EOFError):
        return None


def heard() -> HeardForms | None:
    """The book, while ``DEBILGI_THOUGHT_HEARD`` is on and there is one. Re-read when it changes."""
    from debilgi.config import thought_heard_enabled

    if not thought_heard_enabled():
        return None
    book = ready()
    if book is None:
        return None
    from debilgi.language.own_talk import over

    return over(book, _with)


_SNAPSHOT = ContextVar("forms_snapshot", default=None)


@contextmanager
def one_edition():
    """Check for a changed book once per reading, not once per word."""
    token = _SNAPSHOT.set(lru_cache(maxsize=1)(_current))
    try:
        yield
    finally:
        _SNAPSHOT.reset(token)


def ready() -> HeardForms | None:
    """Only the shared book is pinned. Server layers are still resolved by heard()."""
    return (_SNAPSHOT.get() or _current)()


def _current() -> HeardForms | None:
    path = book_path()
    try:
        return _loaded(str(path), path.stat().st_mtime_ns)
    except OSError:
        return None


_GROWN: dict[tuple[str, str], HeardForms] = {}


def _with(book: HeardForms, own) -> HeardForms:
    """The book with what the people of a server added to it."""
    at = (book.built_at, own.built_at)
    if at not in _GROWN:
        while len(_GROWN) > 8:
            _GROWN.pop(next(iter(_GROWN)))
        _GROWN[at] = replace(
            book, written_for={**own.written_for, **book.written_for},
            small=book.small | set(own.small), seen={**own.seen, **book.seen},
            odd=book.odd | set(own.odd), common=book.common | set(own.common),
            said={**own.said, **book.said}, built_at="|".join(at))
    return _GROWN[at]


# --- what the chain says of a thought ---------------------------------------------------------

_PLACES = {"subject": ("nom",), "direct_object": ("acc", "gen", "ins"), "indirect_object": ("dat",),
           "predicate_complement": ("nom", "ins", "gen")}
_ALIKE = frozenset({"nom", "acc"})
_THINGS = "NHPAQ"
_LEFT_OUT = frozenset({"unread", "time", "condition", "content"})


def fits(book: HeardForms, thought, line: str) -> dict[str, float]:
    """For each place of a thought, how likely the word in it is there what the place needs."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    tokens, weighed = book.weigh(line)
    if not weighed:
        return {}
    where: dict[str, list[int]] = {}
    for i, token in enumerate(tokens):
        where.setdefault(token, []).append(i)

    def at(surface: str, near: int) -> int | None:
        parts = line_tokens(surface)
        places = where.get(parts[-1], ()) if parts else ()
        return min(places, key=lambda i: abs(i - near), default=None)

    found: dict[str, float] = {}
    doing = at(thought.predicate.surface, 0) if thought.predicate.surface else None
    if thought.predicate.lemma == "называться":
        return {}  # «брата зовут Петя»: whom they call is the one who has the name
    if doing is not None and thought.predicate.part_of_speech == "verb" and (
            thought.predicate.lemma != "быть"):
        found["doing"] = sum(v for k, v in weighed[doing].items() if k[0] in "VIMG")
    for d in thought.dependencies:
        head = d.argument.head
        if d.role in _LEFT_OUT or head.part_of_speech == "clause" or head.lemma in {
                "что", "это", "кто"} or (
                "elided", "true") in head.features:
            continue
        i = at(head.surface, doing or 0)
        if i is None:
            continue
        kinds = weighed[i]
        if d.role == thought.focus_role or head.surface.capitalize() in _WORD.findall(line) and any(
                "Name" in r.grammemes and r.is_known
                for r in DEFAULT_MORPHOLOGY.parse_word(head.surface.casefold())):
            continue  # the word that asks; a name with its capital is told by its writing
        if head.part_of_speech == "pronoun" and not any(k[0] == "Q" for k in kinds):
            continue  # «все ушли»: a word that stands for someone here and describes elsewhere
        if head.surface.isupper() and len(head.surface) > 1:
            continue  # «ООО»: a word of first letters has no company of its own
        if d.argument.preposition or book.seen.get(form_key(head.surface), {}).get("N", 0) > 0.5:
            # («5000 тенге»: a thing by its company, but no dictionary tells its case)
            share = sum(v for k, v in kinds.items() if k[0] in _THINGS)
        elif d.role in _PLACES:
            cases = set(_PLACES[d.role])
            may_be = {k[2:5] for k in kinds if k[1:2] == "."}
            if d.role in {"subject", "direct_object"} and may_be >= _ALIKE:
                cases |= _ALIKE  # who does and what is done to look alike: order alone won't tell
            share = sum(v for k, v in kinds.items() if k[0] == "Q" or k[1:2] == "." and (
                k[2:5] in cases) or d.role == "predicate_complement" and k[0] in "SCDF")
        elif d.role == "action_complement":
            share = sum(v for k, v in kinds.items() if k[0] == "I")
        else:
            continue
        found[d.role] = min(found.get(d.role, 1.0), share)
    return found
