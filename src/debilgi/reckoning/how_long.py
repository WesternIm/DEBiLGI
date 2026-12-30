"""How long it was from one date to the other, where a piece found in a text holds the two
(«Сколько лет прожил Петров?» — «3 мая 1801, Тверь — 2 мая 1860»).

The reader finds where it was told, and this one counts. What a month is and how long it lasts was
told to the agent (``hours.Times``); here is only that a year is a number, that it may be counted
back from an era, and that a length is asked of what is told by two dates. With years alone the
length is only near: «примерно 27 лет».
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping
from datetime import date
from fractions import Fraction
from typing import NamedTuple

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.reckoning import hours, measures

_TOKEN = re.compile(r"\d+|[^\W\d_]+")
# (a mark of a source, an amount)
_NOTE = re.compile(r"\[[^\[\]]*\]|\b\d+(?:[.,]\d+|(?:[ \u00a0]\d{3})+)\b")
_ERA = re.compile(r"\s*(?:г\w*\.?\s*)?до\s+(?:н|нашей)\b", re.IGNORECASE)
# (the last date in the piece goes on from the first: «— 28 сентября 1895», «по 1922»)
_JOINS = re.compile(r"(?:[—–]|\b(?:по|до))\s*(?:\d{1,2}\s+)?(?:[^\W\d_]+\s+)?\d{3,4}$")
_NEXT = re.compile(r"\s+[^\W\d_]+")
_LONG_AGO = 10  # (so many years are told with no months beside them)
_WHOLE = ("лет", "месяцев", "дней")  # (how a length is said that was asked with no unit)


class Date(NamedTuple):
    year: int | None
    month: int = 0
    day: int = 0
    end: int = 0


def dates(text: str, times: hours.Times) -> list[Date]:
    """Every date told, in the order told; a year with no word of what else it counts is one."""
    text = _NOTE.sub(lambda m: " " * len(m[0]), text)
    tokens = list(_TOKEN.finditer(text))
    months = {times.rows.one(name): n for n, name in enumerate(_months(times), 1)}
    found, i = [], 0

    def month(at: int) -> int:
        return months.get(times.rows.one(tokens[at][0]), 0) if (
            at < len(tokens) and tokens[at][0].isalpha()) else 0

    def year(at: int) -> int | None:
        return int(tokens[at][0]) if at < len(tokens) and re.fullmatch(
            r"\d{3,4}", tokens[at][0]) and not _counted(tokens, at, months, times) else None

    while i < len(tokens):
        day = int(tokens[i][0]) if re.fullmatch(r"\d{1,2}", tokens[i][0]) else 0
        named = month(i + bool(day))
        if named and (day or year(i + 1) is not None):
            at = i + bool(day) + 1
            told = year(at)
            found.append(Date(told, named, day, tokens[at if told is not None else at - 1].end()))
            i = at + (told is not None)
            continue
        if (alone := year(i)) is not None:
            found.append(Date(alone, end=tokens[i].end()))
        i += 1
    return found


def _months(times: hours.Times) -> list[str]:
    row = ["январь"]
    while len(row) < 12 and (after := times.rows.step(times.rows.one(row[-1]) or "", 1)):
        row.append(after)
    return row


def _counted(tokens, at: int, months: Mapping[str | None, int], times: hours.Times) -> bool:
    """«1500 дней», «300 человек», «200 лет»: so many of something, and no year."""
    after = tokens[at + 1][0] if at + 1 < len(tokens) else ""
    if after and tokens[at].string[tokens[at].end():tokens[at + 1].start()].strip():
        return False  # («1860) — лекарь»)
    if len(after) < 2 or not after.isalpha() or not after[0].islower() or (
            times.rows.one(after) in months):
        return False
    word, sort = measures.lemma(after)
    return sort == "noun" and (word != "год" or after == _WHOLE[0])


def told_by(question: str, piece: str, line: str) -> str | None:
    """By the piece itself, or, where it holds only one of the two dates, by it and the one its
    line joins to it («27 декабря 1822, Доль — 28 сентября 1895»)."""
    at = line.find(piece)
    end = at + len(piece)
    if at >= 0 and (era := _ERA.match(line, end)):
        piece = line[at:era.end()]  # («1412—1403| годах до н. э.»)
    elif at >= 0 and (more := _NEXT.match(line, end)):
        piece = line[at:more.end()]  # («150 или даже 180| лет» are no years)
    if (long := between(question, piece)) is not None:
        return long
    if at < 0 or (held := hours.lesson()) is None or len(dates(piece, held[1])) != 1 or (
            not _asked(question, held[1])[1]):
        return None
    if len(all_of := dates(line, held[1])) == 2:
        return between(question, line)
    after = next((d for d in all_of if d.end > end), None)
    if after is None:
        return None
    joined = line[at:after.end]
    return between(question, joined) if _JOINS.search(joined) else None


def between(question: str, text: str) -> str | None:
    """How long it was by the two dates in the text, if that is what is asked for."""
    if (held := hours.lesson()) is None or "сколько" not in question.casefold():
        return None
    times = held[1]
    asks, unit = _asked(question, times)
    if not asks:
        return None
    if len(found := dates(text, times)) != 2:
        return None
    (one, other), era = found, [bool(_ERA.match(text, d.end)) for d in found]
    if other.year is None:
        return None
    if one.year is None:
        one = one._replace(year=other.year)
    if era[1] and one.year > other.year:
        era[0] = True  # («1890—1850 годах до н. э.»)
    if era[1] and not era[0]:
        return None
    years = other.year - one.year if not any(era) else (
        one.year - other.year if all(era) else one.year + other.year - 1)
    exact = bool(one.month and other.month)
    late = exact and (other.month, other.day) < (one.month, one.day)
    whole = years - late
    if years < 0 or whole < 0:
        return None
    name = measures.lemma(unit)[0] if unit else ""
    if not name:
        months = 12 * years + other.month - one.month - (other.day < one.day)
        unit = _WHOLE[0] if whole >= 2 or not exact else _WHOLE[1] if months >= 2 else _WHOLE[2]
        name = measures.lemma(unit)[0]
    if name == "год":
        if not exact or whole >= _LONG_AGO:
            return _said(Fraction(whole), unit, exact) if whole else None
        rest = 12 * years + other.month - one.month - (other.day < one.day) - 12 * whole
        return " ".join(_said(Fraction(n), name, True) for n, name in (
            (whole, unit), (rest, _WHOLE[1])) if n) or None
    if name == "век":
        return _said(Fraction(round(years / 100)), unit, False) if years >= 50 else None
    if not exact or any(era):
        return None
    if name == "месяц":
        return _said(Fraction(12 * years + other.month - one.month - (other.day < one.day)), unit,
                     bool(one.day and other.day))
    if not (one.day and other.day) or (rate := times.minutes(unit)) is None:
        return None
    if any(d.day > calendar.monthrange(d.year, d.month)[1] for d in (one, other)):
        return None
    days = (date(other.year, other.month, other.day) - date(one.year, one.month, one.day)).days
    many = Fraction(days * 1440) / rate
    return _said(Fraction(round(many)), unit, many.denominator == 1)


def _asked(question: str, times: hours.Times) -> tuple[bool, str]:
    """Is a length asked for, and in what: «сколько лет», or «сколько длилась» with no unit."""
    words = _TOKEN.findall(question)
    at = next((i for i, w in enumerate(words) if w.casefold() == "сколько"), len(words))
    if at + 1 >= len(words):
        return False, ""
    after = words[at + 1]
    if measures.names(after) and times.minutes(after) is not None or measures.lemma(after)[0] in {
            "год", "век"}:
        return True, after
    of = DEFAULT_MORPHOLOGY.best(words[at + 2]) if at + 2 < len(words) else None
    if of is not None and of.case == "genitive" and of.number == "plural":
        return False, ""  # («Сколько есть видов?»)
    return any(
        r.part_of_speech == "verb" for r in DEFAULT_MORPHOLOGY.parse_word(after)), ""


def _said(many: Fraction, unit: str, exact: bool) -> str:
    return ("" if exact else "примерно ") + measures.so_many(many, unit)


__all__ = ["Date", "between", "dates", "told_by"]
