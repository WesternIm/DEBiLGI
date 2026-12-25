"""«У Капы 5 мер вина. У Паде 2 меры вина. Сколько всего мер вина?» (``DEBILGI_THOUGHT_SHARES``).

Things of one kind told one after another, each with its number, over several lines or in one. What
words ask of all of them at once, and what is then done with the numbers, is learnt from a lesson
(``scripts/offline/lessons/listed.txt``). A number is taken only from lines told in one way: where
something was given away or lost in between, that is a story and not a list.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning.ledgers import WAYS, _reckoned

_LESSON = Path(__file__).resolve().parents[3] / "scripts" / "offline" / "lessons" / "listed.txt"
_BACK = 24
_NUMBER = re.compile(r"(?<![\w.,-])\d+(?:[.,]\d+)?(?![\w%]|[.,]\d)")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


@dataclass(frozen=True)
class Row:
    """«У Капы 5 мер вина»: the words before the number and after it."""

    before: tuple[str, ...]
    number: Fraction
    after: tuple[str, ...]
    said: tuple[str, ...] = ()  # (the words after it, as written)


@dataclass
class Lesson:
    ways: dict[frozenset[str], str] = field(default_factory=dict)  # («всего»: their sum)


def lesson() -> Lesson | None:
    try:
        return _learnt(_LESSON, _LESSON.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    may: dict[frozenset[str], set[str]] = {}
    for line in path.read_text("utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        told, asked, answer = line.split("|")
        rows = _rows([told])
        run = [r.number for r in rows]
        may.setdefault(_asking(asked, rows), set(WAYS)).intersection_update(
            name for name, way in WAYS.items() if way(run) == int(answer))
    return Lesson({words: next(iter(ways)) for words, ways in may.items() if len(ways) == 1})


def _lemma(word: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    read = DEFAULT_MORPHOLOGY.best(word.casefold())
    return word.casefold() if read is None else read.lemma


def _asking(question: str, rows: Sequence[Row]) -> frozenset[str]:
    """The words of the question that no line of the list has."""
    told = {w for r in rows for w in (*r.before, *r.after)} - {"у"}
    return frozenset(_lemma(w) for w in _WORD.findall(question)) - told - {"сколько", "они"}


def _rows(lines: Sequence[str]) -> list[Row]:
    """The last things told in one way, each with one number; none where a line tells of the same
    things in another way."""
    from debilgi.language.unread_parts import sentences_of

    found: list[Row] = []
    for one in (s for line in lines[-_BACK:] for s in sentences_of(line) if "?" not in s):
        # («Вот табличка HT 13: у Капы 5, у Паде 2»: what stands before the colon heads the list)
        head, colon, rest = one.partition(": ")
        if colon and len(_NUMBER.findall(rest)) > 1:
            one = rest
        numbers = list(_NUMBER.finditer(one))
        parts = [one] if len(numbers) < 2 else re.split(r"[,;]\s+|:\s+|\n|\s+и\s+", one)
        for part in parts:
            if len(at := list(_NUMBER.finditer(part))) != 1:
                if at:
                    return []
                continue
            said = tuple(_WORD.findall(part[at[0].end():]))
            found.append(Row(tuple(map(_lemma, _WORD.findall(part[:at[0].start()]))), Fraction(
                at[0][0].replace(",", ".")), tuple(map(_lemma, said)), said))
    return found


def _of_one_kind(rows: Sequence[Row], thing: set[str]) -> list[Row] | None:
    """Those told in one way: the same words, but for the one that is each one's own."""
    rows = [r for r in rows if not thing or thing & {*r.before, *r.after}]
    if len(rows) < 2:
        return None
    size = (len(rows[0].before), rows[0].after)
    if any((len(r.before), r.after) != size for r in rows) or not rows[0].before:
        return None
    apart = [n for n in range(size[0]) if len({r.before[n] for r in rows}) > 1]
    if len(apart) != 1 or len({r.before[apart[0]] for r in rows}) < len(rows) or any(
            _is_doing(r.before[apart[0]]) for r in rows):
        return None
    return rows


def _is_doing(lemma: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    read = DEFAULT_MORPHOLOGY.best(lemma)
    return read is not None and read.part_of_speech == "verb"


def asks_of_all(asked: str, before: Sequence[str]) -> bool:
    """Whether the question is of a whole list, answered or not."""
    from debilgi.language.unread_parts import sentences_of

    known = lesson()
    *told, question = sentences_of(asked) or [""]
    return known is not None and "скольк" in question.casefold() and (
        _asking(question, _rows([*before, *told]) or [])) in known.ways


def answered(asked: str, before: Sequence[str]) -> str | None:
    """What is asked of all of the list, with the numbers it is of."""
    from debilgi.language.unread_parts import sentences_of

    if not re.search(r"(?i)\bскольк", asked) or (known := lesson()) is None:
        return None
    *told, question = sentences_of(asked)
    if _NUMBER.search(question):
        return None
    rows = _rows([*before, *told])
    way = known.ways.get(words := _asking(question, rows))
    if way is None or len(rows) < 2:
        return None
    thing = {_lemma(w) for w in _WORD.findall(question)} - words - {"сколько", "они", "у"}
    # (the last told may be the sum of the rest already, in words of its own: «ku-ro 130»)
    closing = rows[-1] if len(rows) > 2 and rows[-1].number == sum(
        r.number for r in rows[:-1]) else None
    kind = _of_one_kind(rows, thing)
    if kind is None and closing is not None:
        kind = _of_one_kind(rows[:-1], thing)
    if kind is None:
        return None
    run = [r.number for r in kind]
    of = _in_so_many(kind, WAYS[way](run)) if way == "sum" else ""
    return f"{_reckoned(way, run, WAYS[way](run))}{of}."


def _in_so_many(rows: Sequence[Row], number: Fraction) -> str:
    """« мер вина»: what is counted, the first of it in the form this number asks for."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def asks(n: Fraction) -> int:  # («1 мера», «2 меры», «5 мер»)
        return 0 if n % 10 == 1 and n % 100 != 11 else (
            1 if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else 2)

    if (heard := next((r.said for r in rows if asks(r.number) == asks(number)), None)):
        return " " + " ".join(heard)
    words = rows[-1].said
    if not words or number.denominator != 1 or DEFAULT_MORPHOLOGY._analyzer is None:
        return ""
    agreed = DEFAULT_MORPHOLOGY._analyzer.parse(words[0])[0].make_agree_with_number(int(number))
    return " " + " ".join((agreed.word if agreed else words[0], *words[1:]))
