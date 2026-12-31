"""«На сколько Волга длиннее Днепра?»: nobody told it, but each length is told. What is asked is
taken apart in two questions to the reader, one of each, and what it brings is reckoned.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from fractions import Fraction

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.reckoning import measures

_WORD = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*")
_TOKEN = re.compile(r"\d+|[^\W\d_]+(?:[-’'][^\W\d_]+)*")  # («в |2019| году» is of the name too)
_SIGNED = re.compile(
    r"\s*(?:±\s*[\d.,]+\s*)?"
    r"((?:\([^\W\d_]+(?:[/·*][^\W\d_]+)+\)|[^\W\d_]+)(?:[/·*][^\W\d_]+)*)")
_MANY = re.compile(r"\d[\d\s\u00a0]*(?:[.,]\d+)?")
_ROOT = 4  # («длин|нее» and «длин|а»: so much of a word is its root)


def answered(question: str, lines: Sequence[str],
             read: Callable[[str], tuple[str, float] | None]) -> tuple[str, float] | None:
    words = _TOKEN.findall(question)
    low = [w.casefold() for w in words]
    if low[:2] not in (["на", "сколько"], ["во", "сколько"]):
        return None
    times = low[0] == "во" and low[2:3] == ["раз"]
    if low[0] == "во" and not times:
        return None
    at = next((i for i, w in enumerate(low) if i > 1 and _more(w)), None)
    if at is None:
        return None
    named = times or bool(measures.names(low[2])) and not words[2][0].isupper()
    named = named and (times or measures.is_measure(words[2]))  # («на сколько |метров|»)
    # («На сколько Волга |длиннее| Днепра?» and «... |старше| Б А»: one on each side)
    one, other = words[3 if named else 2:at], words[at + 1:]
    if not one or not other:
        return None
    root = _more(low[at])[:_ROOT]
    told = _measure(root, lines)
    asks = [(told, one), (told, other)]
    if told is None:
        # («|длина| комнаты больше |ширины| комнаты»: each says itself what is measured)
        if min(len(one), len(other)) < 2 or any(
                measures.lemma(side[0])[1] != "noun" for side in (one, other)):
            return None
        asks = [(measures.lemma(side[0])[0], side[1:]) for side in (one, other)]
    got = []
    for what, name in asks:
        found = read(f"Какая {what} у {' '.join(name)}?")
        if found is None or (many := _number(found[0])) is None:
            return None
        got.append((*many, found[1]))
    (a, of, sure), (b, too, sure2) = got
    if [measures.lemma(w)[0] for w in of.split()] != [
            measures.lemma(w)[0] for w in too.split()] or not b:
        return None
    if times:
        big, small = max(a, b), min(a, b)
        if not small:
            return None
        far = big / small
        near = Fraction(round(far * 10), 10)
        said = measures.so_many(far, "раз") if far == near else (
            f"примерно {float(near):g}".replace(".", ",") + " раза")
    else:
        said = _of(abs(a - b), of)
    # a smaller one cannot be the longer: then one of the two was read wrong
    if a <= b:
        return None
    return (said, min(sure, sure2)) if said else None


def _more(word: str) -> str | None:
    """«глубже»: what it is more of, «глубокий»."""
    return next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)
                 if "COMP" in r.grammemes), None)


def _measure(root: str, lines: Sequence[str]) -> str | None:
    """The name of what is measured, as the text itself has it."""
    for line in lines:
        for word in _WORD.findall(line):
            name, sort = measures.lemma(word)
            if sort == "noun" and name.startswith(root):
                return name
    return None


def _number(piece: str) -> tuple[Fraction, str] | None:
    found = _MANY.search(piece)
    if found is None:
        return None
    many = measures.number(re.sub(r"\s", "", found[0]))
    signed = _SIGNED.match(piece, found.end())
    if many is not None and signed and "/" in signed[1]:
        return many, signed[1]  # («74,03 ± 1,42 |(км/с)/Мпк|»: signs are kept as they stand)
    unit = _WORD.findall(piece, found.end())[:2]  # («797 |квадратных километров|»)
    while len(unit) > 1 and measures.lemma(unit[0])[1] == "noun":
        unit.pop()
    if many is None or not unit or measures.lemma(unit[-1])[1] != "noun":
        return None
    return many, " ".join(unit)


def with_its_unit(piece: str, line: str) -> str:
    """«74,03 ± 1,42| (км/с)/Мпк»: the piece was cut before what it is counted in."""
    at = line.find(piece)
    signed = _SIGNED.match(line, at + len(piece)) if at >= 0 and piece[-1:].isdigit() else None
    return line[at:signed.end()] if signed and "/" in signed[1] else piece


def _of(many: Fraction, unit: str) -> str:
    """«114 квадратных километров»."""
    if "/" in unit:
        return f"{measures.so_many(many, 'раз').rsplit(' ', 1)[0]} {unit}"
    forms = [DEFAULT_MORPHOLOGY.inflect(measures.lemma(w)[0], case="genitive", number="plural") or w
             for w in unit.split()]
    count, last = measures.so_many(many, forms[-1]).rsplit(" ", 1)
    return " ".join((count, *forms[:-1], last))


__all__ = ["answered", "with_its_unit"]
