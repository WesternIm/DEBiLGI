"""Those who know little by themselves speak at the table (``DEBILGI_THOUGHT_NETWORK``).

What sort of thing a name is, how near two words stand to each other in what people write, what is
mostly done with what, whom «он» is: asked alone, none of these ever told which piece of a line is
the answer. Beside the readers and the ties they do. So nobody here decides. Each says what it knows
of a piece as a sign, and what a sign is worth, alone and next to every other sign at the table, was
learnt from questions of people (``scripts/offline/learnt/voices.py`` → ``network.ru.json.gz``). One
who has nothing to say is silent, and what was seen seldom weighs little.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from debilgi.language import sorts
from debilgi.language.learnt_reader import Seen, near
from debilgi.language.sorts import told_plainly

_BOOKS = Path(__file__).resolve().parents[3] / "books"
_WORD = re.compile(r"[^\W\d_]{3,}")
_LOOKED, _HEARD = 6, 2500  # words of a piece looked at; letters of the text gone through for «он»
_MET = (0, 2, 9)  # how often a thing was met with the doing
_ASKED, _ALL, _DOING = (.1, .25, .4, .6), (.05, .12, .2, .3, .45), (.05, .15, .3)
_PLAIN = 2  # a sign of more parts goes alone


@lru_cache(maxsize=1)
def _near_words() -> tuple[Mapping[str, int], np.ndarray] | None:
    path = _BOOKS / "alike.ru.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as told:
        rows = told["vectors"].astype(np.float32)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9
        return {str(word): at for at, word in enumerate(told["words"])}, rows


@lru_cache(maxsize=1)
def _doings() -> Mapping[str, Sequence[str]]:
    """A doing → the things met with it: seldom, sometimes, often."""
    path = _BOOKS / "takes.ru.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as told:
        return json.load(told)


@lru_cache(maxsize=4096)
def _met(doing: str) -> Mapping[str, int] | None:
    told = _doings().get(doing)
    return None if told is None else {
        thing: often for often, some in enumerate(told, 1) for thing in some.split()}


def _over(value: float, steps: Sequence[float]) -> int:
    return sum(value > step for step in steps)


@lru_cache(maxsize=1)
def _network() -> Mapping[str, Mapping[str, float]]:
    path = _BOOKS / "network.ru.json.gz"
    if not path.exists():
        return {"signs": {}, "sure": {}}
    with gzip.open(path, "rt", encoding="utf-8") as told:
        return json.load(told)


def worth() -> Mapping[str, float]:
    """What each sign is worth when all are heard at once, beyond what the reader's book says."""
    return _network()["signs"]


def sure() -> Mapping[str, float]:
    """What tells, once all were heard, that the best piece is the answer. Learnt from questions
    with their answer in the text, and with it taken or cut out."""
    return _network()["sure"]


class Asked:
    """The question, as those at the table need it."""

    def __init__(self, question: Seen, lines: Sequence[Seen], asks: frozenset[str]):
        self.sort = sorts.asked_for(question.low)
        self.word = next((word for word in question.low if word in asks), "-")
        self.named = [told_plainly(word) for i, word in enumerate(question.low)
                      if question.says(i) and word not in asks and len(word) > 3]
        self.doing = next((plain for word, part in zip(question.low, question.parts, strict=True)
                           if part and part[1] in {"verb", "participle"}
                           and (plain := told_plainly(word)) not in {"быть", "являться"}), "")
        self.he = self._where_he_is(lines)
        self.names = [any(near(word, one) for word in line.low for one in self.named)
                      for line in lines]

    def _where_he_is(self, lines: Sequence[Seen]) -> set[int]:
        """The lines that say «он» of someone the question names."""
        from debilgi.language import who_it_is

        text, starts = "", []
        for line in lines:
            starts.append(len(text))
            text += line.text + " "
        return {sum(start <= one.start for start in starts) - 1
                for one in who_it_is.meant(text[:_HEARD])
                if any(near(one.who, name) for name in self.named)}


def signs(asked: Asked, at: int, text: str) -> list[str]:
    """What each has to say of this piece of the line ``at``."""
    said = [f"k|{sorts.sign(asked.sort, text) or ('?' if asked.sort else '-')}",
            f"h|{'he' if at in asked.he else 'no'}|{asked.names[at]:d}"]
    if not asked.sort and (found := sorts.sorts_in(text)):
        said.append(f"k|{asked.word}|{max(found, key=found.__getitem__)}")
    words = [told_plainly(word) for word in _WORD.findall(text)][:_LOOKED]
    if asked.doing and words:
        met = _met(asked.doing)
        said.append("s|unknown" if met is None else
                    f"s|met|{max(met.get(word, 0) for word in words)}")
    if words and (known := _near_words()) is not None:
        at_, rows = known
        here = [rows[at_[word]] for word in words if word in at_]
        if here:
            of = np.stack(here)

            def best(word: str) -> float:
                return float((of @ rows[at_[word]]).max())

            if asked.sort in at_:
                said.append(f"i|asked|{_over(best(asked.sort), _ASKED)}")
            if names := [name for name in asked.named if name in at_]:
                said.append(f"i|all|{_over(sum(map(best, names)) / len(names), _ALL)}")
            if asked.doing in at_:
                said.append(f"i|doing|{_over(best(asked.doing), _DOING)}")
    return said


def company(said: Sequence[str], others: Iterable[str]) -> Iterator[str]:
    """Each sign alone, with those who sat at the table before, and with one another."""
    before = [sign for sign in others if sign.count("|") <= _PLAIN and "far" not in sign]
    for sign in said:
        yield sign
        if not (sign[0] == "k" and sign.count("|") == _PLAIN):
            for other in before:
                yield f"{sign}&{other}"
    for one, other in combinations(sorted(said), 2):
        if one[0] != other[0]:
            yield f"{one}&{other}"


__all__ = ["Asked", "company", "signs", "sure", "worth"]
