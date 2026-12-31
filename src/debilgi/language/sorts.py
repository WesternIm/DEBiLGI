"""What sort of thing a name is: Орёл is a city, Обь a river.

Nobody told him that. People write «город Орёл» and «Обь — река», and it was counted how often a
name stands beside which sort (``scripts/offline/learnt/sorts.py`` → ``books/sorts.ru.json.gz``).
Asked «в каком городе», he hears of each piece whether it names one (``voices.py`` says how much
that is worth beside what the others say). Of a name he never met he says nothing.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

from debilgi.language.morphology import DEFAULT_MORPHOLOGY

NAME = r"[А-ЯЁ][А-ЯЁа-яё]+(?:[- ][А-ЯЁ][а-яё]+)?"
_NAME, _WORD = re.compile(rf"(?<!\w){NAME}(?!\w)"), re.compile(r"[^\W\d_]+")
_AFTER = 3  # words between «какой» and what is asked for («в каком крупном портовом городе»)
_MUCH, _SOME = 0.3, 0.05


@lru_cache(maxsize=1 << 17)
def told_plainly(word: str) -> str:
    """The word as a dictionary has it."""
    best = DEFAULT_MORPHOLOGY.best(word)
    return (word if best is None else best.lemma).casefold().replace("ё", "е")


@lru_cache(maxsize=1 << 17)
def a_thing(word: str) -> str:
    """The word as a dictionary has it, if it is a thing people know."""
    best = DEFAULT_MORPHOLOGY.best(word)
    return told_plainly(word) if best is not None and best.is_known and (
        best.part_of_speech == "noun") else ""


def name_of(text: str) -> str:
    return " ".join(told_plainly(word) for word in _WORD.findall(text.casefold()))


@lru_cache(maxsize=1)
def book() -> Mapping[str, Mapping]:
    path = Path(__file__).resolve().parents[3] / "books" / "sorts.ru.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as told:
        return json.load(told)


def sorts_in(text: str) -> Mapping[str, float]:
    """The sorts the first name he has met in the piece is mostly put to, with their shares."""
    known = book()
    for whole in _NAME.findall(text.replace("\u0301", "")):
        parts = whole.split()
        for one in (whole, parts[0], parts[-1]):
            if (found := known.get(name_of(one))) is not None:
                return found
    return {}


def asked_for(low: Iterable[str]) -> str:
    """«В каком городе родился …»: the sort the question asks for, or nothing."""
    words = [word for word in low if word[:1].isalpha()]
    at = next((i for i, word in enumerate(words) if told_plainly(word) == "какой"), None)
    if at is None:
        return ""
    return next(filter(None, map(a_thing, words[at + 1:at + 1 + _AFTER])), "")


def sign(asked: str, text: str) -> str:
    """What the sort says of the piece; nothing where he does not know."""
    if not asked or not (found := sorts_in(text)):
        return ""
    share = found.get(asked, 0.0)
    return "yes" if share > _MUCH else "some" if share > _SOME else "no"


__all__ = ["NAME", "a_thing", "asked_for", "book", "name_of", "sign", "sorts_in", "told_plainly"]
