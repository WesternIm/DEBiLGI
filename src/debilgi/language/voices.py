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
_TOKEN = re.compile(r"\w+|[^\w\s]")
_NUMBER = re.compile(r"\d+")
_NAME = re.compile(r"\b[^\W\d_a-zа-яё]\w+")
_DASH = re.compile(r"\s[-—–]\s|\d[—–]\d|[—–]")
_BRACKET = re.compile(r"\([^()]*\)")
_HEAD, _INSIDE = 90, 400  # letters before the bracket of a head, and within it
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


@lru_cache(maxsize=1)
def _heads() -> Mapping[str, str]:
    """A doing → the side of the dash, in the bracket a head opens with, that tells of it."""
    path = _BOOKS / "heads.ru.json"
    told = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return {does: side for does, (side, _) in told.items()}


@lru_cache(maxsize=2)
def means(side: str) -> str | None:
    """The doing that side of the dash tells of the oftenest."""
    path = _BOOKS / "heads.ru.json"
    told = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return max((n, does) for does, (where_, n) in told.items() if where_ == side)[1] if told else None


@lru_cache(maxsize=1024)
def head(line: str) -> tuple[int, int, int] | None:
    """The bracket right after what the line is about, with a dash in it: where it opens, where the
    dash stands, where it is shut. «Имя (1863, Тверь — 1944, Париж) — художник»."""
    start = line.find("(")
    if not 0 < start <= _HEAD:
        return None
    deep, dash = 0, 0
    for at in range(start, min(len(line), start + _INSIDE)):
        deep += (line[at] == "(") - (line[at] == ")")
        if not deep:
            return (start, dash, at) if dash else None
        if deep == 1 and not dash and line[at] in "—–" and not (
                line[at - 1].isdigit() and line[at + 1:at + 2].isdigit() and " " not in line[
                    at - 1:at + 2] and _DASH.search(line, at + 1, start + _INSIDE)):
            dash = at
    return None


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
        self.thing = self.sort or (self.named[0] if self.named else "")
        # what is nearest to being asked: the doing, else the thing asked of
        self.close = [word for word, part in zip(question.low, question.parts, strict=True)
                      if part and part[1] in {"verb", "participle"} and len(word) > 3
                      and told_plainly(word) not in {"быть", "являться"}] or [
                          word for i, word in enumerate(question.low)
                          if question.says(i) and word not in asks and len(word) > 3]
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


def _kind(text: str) -> str:
    return "n" if re.search(r"\d", text) else "N" if text.lstrip("«\"(")[:1].isupper() else "w"


def where(asked: Asked, line: str, a: int, b: int) -> list[str]:
    """In what kind of place of its line the piece stands: a line says much with no word for it.
    «Рублёв (1360 — 1428) — иконописец»: who asks when he died wants the second number of the
    bracket. Which place goes with which question is learnt, none is given."""
    kind, before = _kind(line[a:b]), line[:a]
    opened = before.rfind("(")
    if opened >= 0 and before.rfind(")") < opened:
        shut = line.find(")", b)
        inner = line[opened + 1:shut if shut >= 0 else len(line)]
        ahead = before[opened + 1:]
        place = (f"in{len(_DASH.findall(ahead)):d}{len(_DASH.findall(inner)) > 0:d}"
                 f"{min(2, len(_NUMBER.findall(ahead)))}")
        if len(_DASH.findall(before[:opened])) == 0:
            place += "h"  # (a bracket right after what the line is about)
    else:
        bare = _BRACKET.sub(" ", before)
        dash = _DASH.search(bare)
        place = "^" if not bare.strip() else "def" if dash and not bare[dash.end():].strip() else (
            "past" if dash else "out")
    last = _TOKEN.findall(before[-40:])[-1:]
    lead = last[0].casefold() if last and not last[0][0].isdigit() else "0" if last else "^"
    about = asked.doing or asked.thing
    told = any(near(about, word) for word in _WORD.findall(line.casefold())) if about else False
    said = [f"p|{place}{kind}", f"p|{asked.word}|{place}{kind}|a", f"p|{asked.word}|{told:d}|{place}{kind}|t"]
    if about:
        said += [f"p|{about}|{place}{kind}|a|d", f"p|{about}|{lead}{kind}|b|d"]
    # the head of an article tells of doings with no word for them, and which was learnt from articles
    if (side := _heads().get(asked.doing)) and (told_ := head(line)):
        start, dash, end = told_
        its = "out" if not start < a < end else "its" if (a < dash) == (side == "before") else "other"
        said += [f"m|{its}|{kind}", f"m|{asked.word}|{its}|{kind}|a"]
    # who of its kind stands nearer to what is asked of, and how many parts of the line lie between
    met = [found.start() for found in _WORD.finditer(line) if not a <= found.start() < b
           and any(near(found[0].casefold(), one) for one in asked.close)]
    if met:
        def far(x: int, y: int) -> int:
            return min(y - m if m < x else m - x for m in met) if y > x else 99
        mine = min((a - m if m < a else m - b, m) for m in met)
        between = line[mine[1]:a] if mine[1] < a else line[b:mine[1]]
        cut = min(3, len(re.findall(r"[,;()—–]|\s-\s", between)))
        rivals = _NUMBER.finditer(line) if kind == "n" else _NAME.finditer(line) if kind == "N" else ()
        nearer = sum(1 for one in rivals if (one.end() <= a or one.start() >= b) and one.start()
                     and not any(near(one[0].casefold(), w) for w in asked.close)
                     and min(one.start() - m if m < one.start() else m - one.end() for m in met)
                     < mine[0])
        side = "after" if mine[1] < a else "before"
        said += [f"p|nearer{min(3, nearer)}|{kind}", f"p|cut{cut}|{side}", f"p|{asked.word}|{kind}|{min(3, nearer)}|{cut}"]
    return said


def signs(asked: Asked, at: int, text: str, line: str = "", a: int = 0) -> list[str]:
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
    if line:
        said += where(asked, line, a, a + len(text))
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
        if not (sign[0] == "k" and sign.count("|") == _PLAIN) and not (
                sign[0] in "pm" and sign.count("|") > _PLAIN):
            for other in before:
                yield f"{sign}&{other}"
    for one, other in combinations(sorted(said), 2):
        if one[0] != other[0] and not any(
                sign[0] in "pm" and sign.count("|") > _PLAIN for sign in (one, other)):
            yield f"{one}&{other}"


__all__ = ["Asked", "company", "head", "means", "signs", "sure", "worth"]
