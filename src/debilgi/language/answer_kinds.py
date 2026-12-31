"""What kind of answer is waited for: «в каком году» wants a year, «какая река» a name.

No kind is given by hand, neither its name nor what it looks like. Of an answer only the outline is
seen: where small letters stand, where big ones, how many digits in a row, which marks. Outlines
with which people answer alike questions fell together by themselves
(``scripts/offline/learnt/answer_kinds.py`` → ``answer_kinds.ru.json.gz``), and so years parted from
dates and numbers from names. What is asked for by a word seldom met is told by words near to it.
How much it weighs that a piece is of the kind waited for is learnt with all the rest
(``whole_piece.rays``).
"""

from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np

from debilgi.language import sorts

_BOOK = Path(__file__).resolve().parents[3] / "books" / "answer_kinds.ru.json.gz"
_WORD = re.compile(r"[\w-]+")
_LOOKED, _RUN = 4, 4  # words of an answer looked at; digits in a row told apart
_NEAR, _NEAREST, _MET = .35, 12, 5  # how near a word must be, how many are asked, met how often
_OF_ALL, _OF_NEAR = 3.0, 5.0  # so many answers is worth what is so of all questions, of near ones
_LEAST, _MOST = -4.0, 3.0
_SIGNS = {"Ll": "a", "Lu": "A", "Nd": "9"}


def outline(text: str) -> str:
    """«в 1863 году» → «a 94 a», «Андрей Рублёв» → «Aa Aa»."""
    words, told = text.split(), []
    for word in words[:_LOOKED]:
        said, last, run = "", "", 0
        for sign in [*word, None]:
            sort = "" if sign is None else unicodedata.category(sign)
            now = _SIGNS.get(sort, (sign or "") if sort[:1] in {"P", "S"} else "")
            if now == last and now in {"a", "A", "9"}:
                run += 1
                continue
            said += last + (str(min(run, _RUN)) if last == "9" else "")
            last, run = now, 1
        told.append(said)
    return " ".join(told) + ("+" if len(words) > _LOOKED else "")


@lru_cache(maxsize=1)
def _book() -> Mapping:
    if not _BOOK.exists():
        return {}
    with gzip.open(_BOOK, "rt", encoding="utf-8") as told:
        return json.load(told)


@lru_cache(maxsize=1 << 14)
def kind(text: str) -> int:
    """The kind an answer that looks so is of; of one never met, by how it begins. The last kind
    is of those that look like nothing met before."""
    known, words = _book().get("outlines", {}), outline(text).split(" ")
    if (whole := " ".join(words)) in known:
        return known[whole]
    while len(words) > 1:
        words.pop()
        if (begins := " ".join(words)) in known:
            return known[begins]
    return -1


def head(question: str, asks: Iterable[str]) -> str:
    """The word that says what is asked for: «река» of «какая река», else the asking word."""
    low = _WORD.findall(question.lower())
    return sorts.asked_for(low) or next((word for word in low if word in asks), "-")


@lru_cache(maxsize=1)
def _known() -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """The words met often enough that others may be told by them."""
    from debilgi.language import voices

    if (near := voices._near_words()) is None:
        return None
    at, rows = near
    words = [word for word, met in _book().get("asked", {}).items()
             if word in at and sum(met) >= _MET]
    if not words:
        return None
    return words, np.stack([rows[at[word]] for word in words]), np.array(
        [_book()["asked"][word] for word in words], float)


@lru_cache(maxsize=2048)
def waited_for(word: str, but: int | None = None) -> np.ndarray | None:
    """How much likelier each kind is when this is asked for than it is of any question. ``but``:
    one answer of this kind is left out, as it is the lesson itself."""
    from debilgi.language import voices

    book = _book()
    if not book:
        return None
    every = np.array(book["every"], float)
    every /= every.sum()
    told = every * _OF_ALL
    if (known := _known()) is not None and word in voices._near_words()[0]:
        words, stand, met = known
        at, rows = voices._near_words()
        near = stand @ rows[at[word]]
        some = [i for i in np.argsort(-near)[:_NEAREST] if near[i] > _NEAR and words[i] != word]
        if some:
            by = sum(near[i] ** 2 * met[i] / met[i].sum() for i in some)
            told = told + _OF_NEAR * by / by.sum()
    if word in book["asked"]:
        own = np.array(book["asked"][word], float)
        if but is not None and own[but] > 0:
            own[but] -= 1
        told = told + own
    return np.log(np.maximum(told / told.sum(), 1e-4) / every)


def fits(word: str, text: str, but: int | None = None) -> float | None:
    """How well the piece fits what is waited for: above nothing, better than most answers do."""
    if (likely := waited_for(word, but)) is None:
        return None
    return min(_MOST, max(_LEAST, float(likely[kind(text)])))


def signs(word: str, text: str, but: int | None = None) -> dict[str, float]:
    """What is seen of it beside all else that is seen of the piece."""
    if (much := fits(word, text, but)) is None:
        return {}
    return {"w|fits": much, f"w|{round(much)}": 1.0, f"w|cut|{much < -1:d}": 1.0}


__all__ = ["fits", "head", "kind", "outline", "signs", "waited_for"]
