"""Abilities come to be used by themselves: numbers are shown and something is asked of them.

An ability says what it needs (numbers in the order they were shown) and what it gives; which one
a request is for is told nowhere. A lesson shows requests with their answers: every ability is tried
on the numbers of each, and the one that gives the answer is what such words ask for. Where several
give it, the case says nothing. Lines with numbers that ask for nothing are shown too. With no
lesson nothing is asked of any ability.
"""

from __future__ import annotations

import itertools
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning import rows

ENV_LESSON = "DEBILGI_ABILITIES_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_SURE = 3.0  # so many times likelier than that nothing, or something else, is asked
_MAY = 0.2
_FAR = 60  # more numbers than this are no row to look at
_NUMBER = r"(?<![\w.,/:+*=-])\d{1,9}(?![\w/:+*=]|[.,]\d)"
MIN_SHOWN = 2  # so many examples of one way of asking before it is gone by
_BLANK = "?"
_TELLING = frozenset({"noun", "adjective", "adverb", "numeral", "participle"})
NOTHING = "-"
_WORTH = "worth"


def _next(shown: list[int]) -> int | None:
    goes = rows.goes_by(shown)
    return None if goes is None else goes(shown[-1], len(shown) + 1)


# what each gives of numbers in the order they were shown, and how that is written
ABILITIES: dict[str, tuple[Callable[[list[int]], int | None], str]] = {
    "goes on": (_next, "{shown}, {found}"),
    "whole": (sum, "{added} = {found}"),
    "largest": (max, "{found}"),
    "smallest": (min, "{found}"),
    "many": (len, "{found}"),
}


@dataclass(frozen=True)
class Request:
    shown: tuple[int, ...]
    words: frozenset[str]


def heard(text: str) -> Request | None:
    """The numbers a line shows, one after another, and the words around them."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    row = re.search(rf"{_NUMBER}(?:(?:\s*[,;]\s*|\s+)(?:и\s+)?{_NUMBER}){{2,}}", text)
    if row is None or re.search(r"\d", text[:row.start()] + text[row.end():]):
        return None
    shown = tuple(int(n) for n in re.findall(r"\d+", row[0]))
    if len(shown) > _FAR:
        return None
    rest = text[row.end():]
    words = {_lemma(w, DEFAULT_MORPHOLOGY) for w in re.findall(
        r"[^\W\d_]+", f"{text[:row.start()]} {rest}")}
    if re.match(r"\s*(?:[,;]|\.{2,}|…)[\s,;.…]*(?:\?|_+)", rest):
        words.add(_BLANK)  # a place left open right after the row
    return Request(shown, frozenset(words))


def _lemma(word: str, morphology) -> str:
    read = morphology.best(word.casefold())
    return word.casefold() if read is None else read.lemma


@dataclass(frozen=True)
class Lesson:
    # ability (or one way it was asked for in talk, ``ability|words``) → word → requests with it
    met: dict[str, Counter]
    many: Counter  # ability → requests
    known: frozenset[str]

    def asks_for(self, words: frozenset[str]) -> str | None:
        """What such words ask for, where it is clear."""
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        told = words & self.known
        if not told or len(told) * 2 < len(words) or any(
                (read := DEFAULT_MORPHOLOGY.best(word)) is None or read.part_of_speech in _TELLING
                for word in words - told):
            return None  # («какое число самое красивое»: the word it goes by was never shown)
        # (how often each stood there as a share, so that being shown more often is no reason; a
        # word not met there yet may still come, as far as it comes anywhere)
        anywhere = {w: sum(of[w] / self.many[a] for a, of in self.met.items()) / len(self.met)
                    for w in told}
        scores = {ability: sum(math.log(of[w] / self.many[ability] + _MAY * anywhere[w])
                               for w in told) for ability, of in self.met.items()}
        best: dict[str, float] = {}
        for way, score in scores.items():
            ability = way.split("|", 1)[0]
            best[ability] = max(score, best.get(ability, score))
        first, *others = sorted(best, key=best.__getitem__, reverse=True)
        return None if first == NOTHING or others and (
            best[first] - best[others[0]] < math.log(_SURE)) else first


    def also(self, shown: dict[str, int]) -> Lesson:
        """With what was shown in talk (``way`` → examples of it). Each way stands by itself beside
        what the lesson says of the same ability, and makes none of its words rarer."""
        met, many = dict(self.met), Counter(self.many)
        for way, times in shown.items():
            ability, words = way.split("|", 1)
            if ability in ABILITIES:
                met[way] = Counter(dict.fromkeys(words.split(), times))
                many[way] = times
        return Lesson(met, many, frozenset(w for of in met.values() for w in of))


def _given_by(request: Request, answer: str) -> str | None:
    """The one ability that gives this answer of these numbers."""
    gives = [name for name, (does, _) in ABILITIES.items()
             if str(does(list(request.shown))) == answer]
    return gives[0] if len(gives) == 1 else None


def learn(cases) -> Lesson:
    """``cases``: (a request, the answer to it or ``-``)."""
    met: dict[str, Counter] = defaultdict(Counter)
    many: Counter = Counter()
    for line, answer in cases:
        if (request := heard(line)) is not None and (
                name := NOTHING if answer == NOTHING else _given_by(request, answer)):
            met[name].update(request.words)
            many[name] += 1
    return Lesson(dict(met), many, frozenset(w for of in met.values() for w in of))


# --- the worth of something that has a name -----------------------------------------------------


def asks_worth(question: str, names: set[str]) -> bool:
    """Whether what is asked of a named amount is how much it is («Чему равна цена?», not «Где
    цена?»), as the requests of the lesson with formulas in them show."""
    return (known := _worths()) is not None and known.asks_for(
        _around_names(question, names)) == _WORTH


def _around_names(question: str, names: set[str]) -> frozenset[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return frozenset(
        "·" if word in names or lemma in names else lemma
        for word in re.findall(r"[^\W\d]\w*", question)
        for lemma in [_lemma(word, DEFAULT_MORPHOLOGY)])


def _worths() -> Lesson | None:
    try:
        return _learnt_worths(_path(), _path().stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt_worths(path: Path, _changed: int) -> Lesson:
    from debilgi.reckoning.written import answered as in_signs

    met: dict[str, Counter] = {_WORTH: Counter(), NOTHING: Counter()}
    many: Counter = Counter()
    for line, answer in _cases(path):
        told, _, question = line.rpartition(". ")
        if "=" not in told:
            continue
        found = in_signs(line)
        if answer != NOTHING and (found is None or not found.endswith(f"= {answer}")):
            continue  # (an answer that does not come out teaches nothing)
        way = NOTHING if answer == NOTHING else _WORTH
        words = {w if len(w) == 1 else w.casefold() for w in re.findall(r"[^\W\d]\w*", told)}
        met[way].update(_around_names(question, words))
        many[way] += 1
    return Lesson(met, many, frozenset(w for of in met.values() for w in of))


# --- examples people show in talk ---------------------------------------------------------------


def shown_in(lines: list[str]) -> list[str]:
    """The requests of a talk whose answer came right after them and was worked out to be so, each
    as what was used and the words it was asked with (no numbers and no lines are kept); one for
    each set of numbers it was shown on."""
    ways = {}
    for line, after in itertools.pairwise(lines):
        if (request := heard(line)) is not None and request.words and (
                answer := re.fullmatch(r"\W*(\d{1,9})\W*", after)) and (
                name := _given_by(request, answer[1])):
            ways[request.shown, f"{name}|{' '.join(sorted(request.words))}"] = None
    return [way for _, way in ways]


def agreeing(shown: dict[str, int]) -> dict[str, int]:
    """What was shown often enough and takes nothing from what the lesson teaches."""
    kept: dict[str, int] = {}
    if (ready := _ready()) is None:
        return kept
    known, cases = ready
    right = [words for words, ability in cases if known.asks_for(words) == ability]
    before = {words: known.asks_for(words) for words in right}
    for way, times in sorted(shown.items(), key=lambda one: (-one[1], one[0])):
        if times >= MIN_SHOWN:
            tried = known.also({**kept, way: times})
            if all(tried.asks_for(words) == was for words, was in before.items()):
                kept[way] = times
    return kept


def _ready() -> tuple[Lesson, tuple] | None:
    try:
        return _learnt(_path(), _path().stat().st_mtime_ns)
    except OSError:
        return None


def _path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "abilities.txt"


def _cases(path: Path) -> list[tuple[str, str]]:
    return [tuple(line.rsplit("|", 1)) for line in path.read_text(
        encoding="utf-8").splitlines() if "|" in line and not line.startswith("#")]


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> tuple[Lesson, tuple]:
    """The lesson, and the words of each of its requests with what they ask for."""
    cases, told = _cases(path), []
    for line, answer in cases:
        if request := heard(line):
            told.append((request.words, None if answer == NOTHING else _given_by(request, answer)))
    return learn(cases), tuple(told)


def lesson(so_far: Iterable[str] = ()) -> Lesson | None:
    """What was shown in the ready lesson and, over it, on this server and in this very talk."""
    from debilgi.language import own_talk

    if (ready := _ready()) is None:
        return None
    own = own_talk.here()
    shown = Counter(own.shown if own is not None else ())
    if ways := shown_in(list(so_far)):
        shown = agreeing(shown + Counter(ways))
    return ready[0].also(shown) if shown else ready[0]


def answered(text: str, so_far: Iterable[str] = (), *, receipt=None) -> str | None:
    """What was asked of the numbers in the turn, in signs. Where it is clear what is asked and the
    ability finds nothing (a row with no law it can see), the place stays open: «1, 2, 4, 16, ?»."""
    if (request := heard(text)) is None or (known := lesson(so_far)) is None or (
            ability := known.asks_for(request.words)) is None:
        return None
    does, told = ABILITIES[ability]
    if (found := does(list(request.shown))) is None:
        found = _BLANK
    if receipt is not None:
        # A continuation is an extrapolation: the native search compares
        # minimal laws, not a proof that the world must follow one of them.
        receipt.update(status="missing" if found == _BLANK else
                       "extrapolated" if does is _next else "ready",
                       operation=ability, observed=request.shown, value=found)
    return told.format(shown=", ".join(map(str, request.shown)), found=found,
                       added=" + ".join(map(str, request.shown)))
