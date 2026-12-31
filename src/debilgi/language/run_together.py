"""Words written with nothing between them: «приветкакдела».

The ears do not decide by themselves.  They give the few cuts that people's lines make likely (the
chain of ``heard_forms``: which kinds of word follow which, and which words bring them), the whole
unknown word among them; which of them was said is for the mind, by the thought it makes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from functools import lru_cache

import numpy as np

from debilgi.language import reading_budget
from debilgi.language.heard_forms import _END, _START, HeardForms, form_key

_RUN = re.compile(r"[^\W\d_]+")
# where a word begins inside a run: «АняИОля»
_BEGINS = re.compile(
    r"(?<=[^\W\d_A-ZА-ЯЁ])[A-ZА-ЯЁ]|[A-ZА-ЯЁ](?=[^\W\d_A-ZА-ЯЁ])")
_HELD = frozenset("-_/@#:'’0123456789")  # what holds a word to what stands by it
_JOINS = frozenset("-_/@#:+=*")
_GLUED = 6.0  # how much likelier (in e's) words are to be written apart than together
_SPACED = 12.0  # and by one who sets the other words of the line apart
_AGAIN = 2.0  # one who did so once does so again
_SLIP = 8.0  # how much likelier a word is to be written right than with a slip
_NEAR = 12.0  # a cut so much less likely than the best is not thought of
_CLEAR = 1.5  # what is no likelier than that than another is not clear
_NO_NAME = 3.0  # and than for what is no name to be written with a capital
_MADE = 10.0  # and than for a new one to be made on it
_CAPITAL = 6.0  # a capital is where a word begins, not inside it
_TOLD = 4.0  # how much likelier a line is said that says something
_LEFT = 1.0  # what a word costs that the thought has no place for
CONSIDERED = 10  # cuts the mind is given
_CHOOSING: ContextVar[bool] = ContextVar("choosing", default=False)
LEAST = 5  # a shorter word is not taken for several
LONGEST = 24  # letters in one word
NEW_FROM = 3  # letters in a word that nobody knows, among others
MOST_NEW = 24  # kinds it may be
BEAM = 48  # ways kept at each place
SAME = 4  # and of them, those that end in one kind
_HARDLY = 0.1  # so often is a word of the dictionary said that nobody was heard to say


_WHOLE = 16  # a line of so many words is heard whole
_BESIDE = 6  # and of a longer one so many beside the place


@lru_cache(maxsize=200_000)
def _in_dictionary(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return DEFAULT_MORPHOLOGY.knows(word) and any(
        r.is_known and r.corrected_form is None and not r.grammemes & {"Abbr", "Init"}
               for r in DEFAULT_MORPHOLOGY.parse_word(word))


def is_word(book: HeardForms, word: str) -> bool:
    word = form_key(word)
    return len(word) > 1 and (word in book.common or word in book.written_for) or (
        _in_dictionary(word))


def _brings(book: HeardForms, word: str) -> dict[str, float]:
    """How likely (in logs) each kind is to bring this word: by how often people said it."""
    chain, known = book.chain, is_word(book, word) or word in book.odd
    if worn := chain.worn.get(word):
        return {k: math.log(max(v, 1e-9)) for k, v in worn.items()}
    if not known:
        looks = _letters(book.built_at, book.lines).looks(word)
        return {k: v + looks for k, v in _of_new(book.built_at, book.lines)}
    kinds = book._worn(word)
    often = book.said.get(word, _HARDLY) / len(kinds)
    words = _words(book.built_at, book.lines)
    return {k: math.log(often / (words * chain.share[chain.index[k]] + 1)) for k in kinds}


def _long(word: str) -> bool:
    """Long enough to be several words, or with a word begun inside («УОли»)."""
    return len(word) >= LEAST or bool(_BEGINS.search(word, 1))


def cuts(book: HeardForms, line: str, most: int = 6) -> list[tuple[float, str]]:
    """The likeliest readings of the line by where its words end, the best first, each with how
    likely it is (in logs). Only what is no word already is cut."""
    if not book.said or book.chain is None:  # a book that never counted
        return [(0.0, line)]
    pieces: list[tuple[str, bool]] = []  # (what is written, may it be several words)
    end = 0
    for word in _RUN.finditer(line):
        if between := line[end:word.start()].strip():
            pieces += [(mark, False) for mark in re.findall(r"[\w'-]+|[^\w\s]", between)]
        around = line[:word.start()][-1:], line[word.end():][:2]
        glued = around[0] in _HELD or around[1][:1] in _HELD or (  # («some.site», «2кг»)
            around[0] == "." or around[1][:1] == "." and around[1][1:].isalnum())
        pieces.append((word[0], _long(word[0]) and not glued and not is_word(book, word[0])))
        end = word.end()
    pieces += [(mark, False) for mark in re.findall(r"[\w'-]+|[^\w\s]", line[end:])]
    if not any(several for _, several in pieces):
        return [(0.0, line)]
    follows = _logs(book.built_at, book.lines)
    found = _likeliest(book, follows, pieces)[:most]
    whole = tuple(written for written, _ in pieces)
    if all(said != whole for _, said in found):  # as it is written, it is always thought of
        found += _likeliest(book, follows, [(written, False) for written, _ in pieces])[:1]
    return [(score, _set_apart(line, said)) for score, said in found]


def _likeliest(book: HeardForms, follows, pieces) -> list[tuple[float, tuple[str, ...]]]:
    chain = book.chain
    ways = [(0.0, chain.index[_START], ())]
    for written, several in pieces:
        ways = _through(book, follows, ways, written, several)
    last = chain.index[_END]
    best: dict[tuple, float] = {}
    for score, kind, said in ways:
        score += float(follows[kind, last])
        if score > best.get(said, -math.inf):
            best[said] = score
    return sorted(((v, k) for k, v in best.items()), reverse=True)


def _numbers_apart(book: HeardForms, line: str) -> str:
    """«3яблока»: a number and the word it stands by («MP3», «2кг», «some5@site» are one)."""
    def known(word: str) -> bool:
        return is_word(book, word) and len(word) >= NEW_FROM or _long(word) and all(
            is_word(book, part) for part in cuts(book, word)[0][1].split())

    if not any(c.isdigit() for c in line):
        return line
    parts = re.findall(r"\s+|\S+", line)
    for i, part in enumerate(parts):
        pieces = re.findall(r"[^\W\d_]+|[\d.,]*\d|[^\w\s]", part)
        if "".join(pieces) == part and not set(part) & _JOINS and all(
                known(piece) for piece in pieces if piece[0].isalpha()):
            parts[i] = re.sub(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)", " ", part)
    return "".join(parts)


def _two_or_one(book: HeardForms, said: tuple[str, ...], word: str) -> float:
    """«вместе» and «в месте» are both good: which of them people say, and how much more."""
    out = 0.0
    if (two := book.said_as_two.get(word)) and (one := book.said.get(word, 0)) < two:
        out += math.log((one + 0.5) / (two + 0.5))
    both = form_key(said[-1]) + word if said else ""
    if both in book.said and (two := book.said_as_two.get(both, 0)) < book.said[both]:
        out += math.log((two + 0.5) / (book.said[both] + 0.5))
    return out


def _slip(book: HeardForms, word: str, brings: dict[str, float]) -> dict[str, float]:
    """A word nobody knows may be a known one with a slip in it («политизированая»), or made on
    one («техпаспорт»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    out = dict(brings)
    looks = _letters(book.built_at, book.lines)
    for at in range(2, len(word) - LEAST + 2):  # («техпаспорт»: a word made on another)
        if is_word(book, word[at:]):
            made = looks.looks(word[:at]) - _MADE
            for kind, cost in _brings(book, word[at:]).items():
                out[kind] = max(out.get(kind, -math.inf), cost + made)
    for right in {r.corrected_form for r in DEFAULT_MORPHOLOGY.parse_word(word)
                  if r.corrected_form} - {word}:
        for kind, cost in _brings(book, form_key(right)).items():
            out[kind] = max(out.get(kind, -math.inf), cost - _SLIP)
    return out


@contextmanager
def as_written() -> Iterator[None]:
    """What is read inside is taken as it was written."""
    token = _CHOOSING.set(True)
    try:
        yield
    finally:
        _CHOOSING.reset(token)


_ENDED = re.compile(r"(?<=[.!?…])(\s+)(?=[A-ZА-ЯЁ«\"—])")


def apart(line: str) -> str:
    """The line with its words set apart, when it says something then and it is clear what."""
    from debilgi.config import thought_apart_enabled
    from debilgi.language.heard_forms import heard

    if _CHOOSING.get() or not thought_apart_enabled() or (book := heard()) is None:
        return line
    from debilgi.language.own_talk import told_near

    # (what was run together is a matter of its own sentence, the rest need not be heard for it)
    stamp = (book.built_at, told_near(line))
    return "".join(part if part.isspace() else _apart(stamp, part)
                   for part in _ENDED.split(line) if part)


@lru_cache(maxsize=4096)
def _apart(_stamp, line: str) -> str:
    from debilgi.language.heard_forms import heard

    spaced = len(line.split()) > 1  # by one who does write spaces
    line = _numbers_apart(heard(), line)
    found = cuts(heard(), line, CONSIDERED)
    if not found or found[0][1] == line and len(found) == 1:
        return line
    runs = _RUN.findall(line)
    costs = _SPACED if spaced else _GLUED
    ways = sorted(((score - (costs + _AGAIN * (opened - 1) if (
        opened := _opened(runs, said)) else 0.0), said)
                   for score, said in found), reverse=True)
    near = [way for way in ways if way[0] > ways[0][0] - _NEAR]
    if len(near) == 1:  # (nothing to choose from)
        return near[0][1]
    told, begins, ends = [], *_where_they_part([way[1] for way in near])
    for score, said in near:
        words = said.split(" ")  # (a long line is heard only near the place in question)
        says, left = _says(" ".join(words[begins:len(words) - ends]), _new_places(line, said))
        told.append((score + (_TOLD - _LEFT * left if says else 0.0), said, says))
    told.sort(key=lambda way: way[0], reverse=True)
    best, said, says = told[0]
    # another cut, as likely, that says something else: it is not known what was said
    unclear = any(best - score < _CLEAR and other and other != says for score, _, other in told[1:])
    if unclear or said != line and not says and any(way[1] == line and way[2] for way in told):
        return line
    return said


def _where_they_part(ways: list[str]) -> tuple[int, int]:
    """How many words from either end are the same in all of them, but for a few near by."""
    words = [way.split(" ") for way in ways]
    if max(map(len, words)) <= _WHOLE:
        return 0, 0
    short = min(map(len, words))
    same = next((i for i in range(short) if len({w[i] for w in words}) > 1), short)
    after = next((i for i in range(short - same) if len({w[-1 - i] for w in words}) > 1),
                 short - same)
    return max(0, same - _BESIDE), max(0, after - _BESIDE)


def _new_places(line: str, said: str) -> frozenset[str]:
    """The words for places («в», «с») that only the cut brought in."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    new = Counter(_words_of(said)) - Counter(_words_of(line))
    return frozenset(w for w in new if any(
        r.part_of_speech == "preposition" for r in DEFAULT_MORPHOLOGY.parse_word(w)[:1]))


def _words_of(line: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", line.casefold())


def _opened(runs: list[str], said: str) -> int:
    """How many of the runs of letters are cut in what is taken to be said."""
    words = Counter(_RUN.findall(said))
    return sum((Counter(runs) - words).values())


def _says(line: str, places: frozenset[str] = frozenset()) -> tuple[tuple, int]:
    """What the mind makes of the line, if it is sure of it, and how many words it leaves out.
    One of ``places`` left out is no small thing: «Кляпс зумрик» is no «кляп с зумрик»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.soundness import sound

    choosing = _CHOOSING.set(True)
    try:
        thoughts = sound(read_thoughts(line, freely=False), line)
    finally:
        _CHOOSING.reset(choosing)
    held = set(_words_in(thoughts))
    if places - held:
        return (), 0
    left = sum(form_key(word) not in held and not held & {
        r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)} for word in _RUN.findall(line))
    return tuple((t.predicate.lemma, t.negated, tuple(sorted(
        (d.role, d.argument.head.lemma) for d in t.dependencies))) for t in thoughts), left


def _words_in(told):
    """All the words a thought is made of."""
    if isinstance(told, str):
        yield from (form_key(word) for word in _RUN.findall(told))
    elif isinstance(told, (tuple, list, frozenset)):
        for part in told:
            yield from _words_in(part)
    elif is_dataclass(told):
        for part in fields(told):
            yield from _words_in(getattr(told, part.name))


@lru_cache(maxsize=2)
def _of_new(stamp: str, lines: int) -> list[tuple[str, float]]:
    """The kinds that bring words never met, and how likely each is to bring one."""
    from debilgi.language.heard_forms import heard

    book = heard()
    kinds = sorted(book.chain.open_kinds.items(), key=lambda kind: -kind[1])[:MOST_NEW] or [
        (kind, 0.0) for kind in book.chain.kinds if kind[0] in "NH"][:MOST_NEW]
    new = max(book.said_hardly, 1)
    return [(kind, math.log(min(max(v, 1e-6) * new, 0.5))) for kind, v in kinds]


class Letters:
    """How words look: which letter comes after which two."""

    def __init__(self, words) -> None:
        self.after: Counter = Counter()
        self.pairs: Counter = Counter()
        for word in words:
            marked = f"  {word} "
            for i in range(2, len(marked)):
                self.after[marked[i - 2:i + 1]] += 1
                self.pairs[marked[i - 2:i]] += 1

    def looks(self, word: str) -> float:
        marked = f"  {word} "
        return sum(math.log((self.after[marked[i - 2:i + 1]] + 0.5) / (
            self.pairs[marked[i - 2:i]] + 0.5 * 33)) for i in range(2, len(marked)))


@lru_cache(maxsize=2)
def _letters(stamp: str, lines: int) -> Letters:
    from debilgi.language.heard_forms import heard

    return Letters(heard().said)


@lru_cache(maxsize=2)
def _words(stamp: str, lines: int) -> int:
    from debilgi.language.heard_forms import heard

    return sum(heard().said.values())


@lru_cache(maxsize=2)
def _logs(stamp: str, lines: int):
    from debilgi.language.heard_forms import heard

    # what the book left out as too rare is no less likely than its own words are
    chain = heard().chain
    return np.log(np.maximum(chain.follows, np.clip(chain.share, 1e-7, 1e-5)[None, :]))


def _through(book, follows, ways, written: str, several: bool):
    """All ways on through one run of letters."""
    index = book.chain.index
    at: list = [[] for _ in range(len(written) + 1)]
    at[0] = ways
    for start in range(len(written)):
        reading_budget.check()
        if not at[start]:
            continue
        here = _best_of(at[start])
        at[start] = []
        scores, kinds = np.array([w[0] for w in here]), [w[1] for w in here]
        ends = set(range(start + 1, min(len(written), start + LONGEST) + 1)) if several else set()
        for end in sorted(ends | {len(written)}):
            word = form_key(written[start:end])
            inside = len(_BEGINS.findall(written, start + 1, end))
            if several and end - start < NEW_FROM and not is_word(book, word):
                continue
            brings = _brings(book, word)
            if not start and end == len(written) and not is_word(book, word):
                brings = _slip(book, word, brings)
            to = [index[kind] for kind in brings]
            if here[0][2] and written[start].isupper():  # inside a line, it is mostly a name
                brings = {k: v if k[0] == "H" else v - _NO_NAME for k, v in brings.items()}
            come = scores[:, None] + follows[np.ix_(kinds, to)] + np.array(
                list(brings.values())) - inside * _CAPITAL
            come = come + np.array([[_two_or_one(book, said, word)] for _, _, said in here])
            order = np.argsort(-come, axis=0)[:SAME]
            for column, kind in enumerate(to):
                at[end] += [(float(come[row, column]), kind,
                             (*here[row][2], written[start:end])) for row in order[:, column]]
    return _best_of(at[-1])


def _best_of(ways):
    """The best ways on, with no more than a few to one kind."""
    out, met, said = [], Counter(), set()
    for way in sorted(ways, key=lambda way: way[0], reverse=True):
        if met[way[1]] < SAME and way[1:] not in said:
            met[way[1]] += 1
            said.add(way[1:])
            out.append(way)
            if len(out) == BEAM:
                break
    return out


def _set_apart(line: str, said: tuple[str, ...]) -> str:
    """The line as it is, with a space where one word ends right at the next."""
    out, end = "", 0
    for word in said:
        start = line.index(word, end)
        between = line[end:start]
        out += between or (" " if out and out[-1].isalpha() and word[0].isalpha() else "")
        out += word
        end = start + len(word)
    return out + line[end:]
