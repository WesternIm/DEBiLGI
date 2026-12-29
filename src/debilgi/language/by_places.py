"""A line nobody could read whole, word by word: each word finds the doing it belongs to and the
place it has there (``DEBILGI_THOUGHT_LOOSE``).

No shape of a sentence is asked for. What pulls a word to a doing — its form, the small word before
it, what stands between them, whether the two agree, who else could take the place — was weighed on
live lines the agent read itself with no doubt (``scripts/offline/learnt/places.py``,
``books/places.ru.json``): a sign that led to the right place grew, one that led past it faded.
How far the best place is before the next one is how sure the agent is; below ``SURE`` the word
stays without a place, and is told as left (``left_without_a_place``) and not passed over.

What found its place is put as a plain line and read as every line is, so it is measured by the
same doubts. It comes out as a guess and never as something told for sure."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language.productive_nlg import ClauseThought

_BOOKS = Path(__file__).resolve().parents[3] / "books"
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*|[^\w\s]")
PLACES = "by_places"  # (evidence)
SURE = 5.0
_THING = frozenset({"noun", "pronoun", "proper_noun", "number", "abbreviation"})
_DOES = frozenset({"verb", "predicate", "participle", "adjective"})
_TELLS_MORE = frozenset({"adjective", "participle", "number", "pronoun", "adverb"})
WHO, WHAT, ELSE = "s", "o", "x"
_MOST = 40  # words of a line


@dataclass(frozen=True, slots=True)
class Doing:
    kind: str
    number: str | None
    gender: str | None
    person: str | None
    takes: str
    lemma: str


@dataclass(frozen=True, slots=True)
class Look:
    part: str
    cases: frozenset[str]
    named: frozenset[tuple]  # (number, gender, person) of the forms that may be who does it
    alive: str | None
    doing: Doing | None

    @property
    def thing(self) -> bool:
        return self.part in _THING and self.doing is None


@lru_cache(maxsize=32768)
def look(word: str) -> Look:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if not word[0].isalpha():
        return Look("number" if word[0].isdigit() else "mark", frozenset(), frozenset(), None, None)
    reads = DEFAULT_MORPHOLOGY.parse_word(word)
    most = max((r.score for r in reads), default=1.0)
    reads = [r for r in reads if r.score >= 0.04 * most][:8]
    if not reads:
        return Look("mark", frozenset(), frozenset(), None, None)
    part, doing = reads[0].part_of_speech or "none", None
    does = next((r for r in reads if r.part_of_speech in {"verb", "predicate"}
                 or r.grammemes & {"PRTS", "ADJS"}), None) if part in _DOES else None
    if part == "gerund":
        does = reads[0]
    if does is not None:
        marks, features = does.grammemes, does.features()
        kind = "gerund" if part == "gerund" else "infinitive" if "INFN" in marks else (
            "short" if marks & {"PRTS", "ADJS"} else "state" if (
                does.part_of_speech == "predicate") else "told")
        doing = Doing(kind, features.get("number"), features.get("gender"), features.get(
            "person"), "tran" if "tran" in marks else "intr" if "intr" in marks else "?",
                      does.lemma)
    return Look(part, frozenset(r.case for r in reads if r.case), frozenset(
        (r.number, r.gender, r.person or "third") for r in reads if r.case == "nominative"), next(
            (r.animacy for r in reads if r.animacy), None), doing)


@dataclass(frozen=True, slots=True)
class Line:
    words: tuple[str, ...]
    low: tuple[str, ...]
    looks: tuple[Look, ...]
    doings: tuple[int, ...]


def seen(text: str) -> Line:
    words = tuple(WORD.findall(text))
    low = tuple(w.casefold() for w in words)
    looks = tuple(map(look, low))
    return Line(words, low, looks, tuple(i for i, one in enumerate(looks) if one.doing))


def brought_by(line: Line, at: int) -> int | None:
    """Where the small word stands that brings this one, past what describes it."""
    for j in range(at - 1, max(-1, at - 5), -1):
        part = line.looks[j].part
        if part == "preposition":
            return j
        if part not in _TELLS_MORE or part == "pronoun" and not (
                line.looks[j].cases & line.looks[at].cases):
            return None
    return None


def _goes(named, doing: Doing) -> bool:
    return any((number is None or doing.number in {None, number}) and (
        gender is None or doing.gender in {None, gender}) and (
        doing.person in {None, person}) for number, gender, person in named)


def pulls(line: Line, at: int, to: int) -> list[str]:
    """The signs by which the word goes, or does not go, with the doing."""
    looks, low = line.looks, line.low
    one, doing = looks[at], looks[to].doing
    a, b = min(at, to), max(at, to)
    small = brought_by(line, at)
    by = "" if small is None else low[small]
    form, side = f"c={'/'.join(sorted(one.cases))}|p={bool(by)}", "L" if at < to else "R"
    past = sum(a < x < b for x in line.doings)
    marks = sum(not low[x][0].isalnum() for x in range(a + 1, b))
    ties = sum(looks[x].part == "conjunction" for x in range(a + 1, b))
    far = min(b - a, 6)
    agree = "-" if not one.named else "y" if _goes(one.named, doing) else "n"
    before = looks[at - 1].part if at else "^"
    if before == "adjective":
        before = "a" + (looks[at - 2].part if at > 1 else "^")
    between = [x for x in range(a + 1, b) if looks[x].thing and brought_by(line, x) is None]
    who = sum("nominative" in looks[x].cases for x in between)
    what = sum("accusative" in looks[x].cases for x in between)
    rivals = [looks[x] for x in range(len(looks)) if x != at and looks[x].thing and not any(
        min(x, to) < q < max(x, to) for q in line.doings) and brought_by(line, x) is None]
    may = min(sum(_goes(r.named, doing) for r in rivals), 2)
    done = min(sum("accusative" in r.cases for r in rivals), 2)
    only = min(sum(r.cases == {"nominative"} for r in rivals), 1)
    found = [
        form, f"{form}|{doing.kind}|{side}", f"by={by}", f"{form}|by={by}",
        f"past={past}|m={min(marks, 2)}", f"past={past}|{side}|{far}",
        f"m={min(marks, 2)}|t={min(ties, 2)}|{side}", f"ag={agree}|{doing.kind}|{form}",
        f"ag={agree}|{doing.takes}|{side}|{form}", f"{one.part}|{doing.kind}|{one.alive}",
        f"end={low[at][-3:]}|p={bool(by)}", f"tr={doing.takes}|{form}",
        f"before={before}|{form}|{far == 1}", f"d={doing.lemma}|{form}|by={by}",
        f"d={doing.lemma}", "any", f"{form}|who={min(who, 2)}|what={min(what, 2)}|{side}",
        f"{form}|{side}|may={may}|done={done}|ag={agree}",
        f"only={only}|ag={agree}|{form}|{doing.takes}",
        f"{side}|{one.alive}|ag={agree}|{form}|may={may}"]
    if one.part == "pronoun":
        found.append(f"w={low[at]}|{side}|{doing.takes}")
    return found


def stays(line: Line, at: int) -> list[str]:
    """The signs that the word belongs to no doing but to another word."""
    one, small = line.looks[at], brought_by(line, at)
    form = "/".join(sorted(one.cases))
    before = line.looks[at - 1].part if at else "^"
    x = at - 1
    while x > 0 and line.looks[x].part in {"adjective", "preposition", "participle"}:
        x -= 1
    of = line.looks[x].part if at else "^"
    return [f"N|{form}|by={'' if small is None else line.low[small]}|{before}|{of}",
            f"N|{form}|p={small is not None}|{of}", f"N|{one.part}|{before}",
            f"N|n={min(len(line.doings), 3)}", "N"]


def ways(line: Line, at: int):
    """Every place the word may have, and what speaks for it."""
    yield None, stays(line, at)
    for to in line.doings:
        signs = pulls(line, at, to)
        for place in (WHO, WHAT, ELSE):
            yield (to, place), [f"{place}|{s}" for s in signs]


@lru_cache(maxsize=1)
def weights() -> dict[str, float]:
    try:
        return json.loads((_BOOKS / "places.ru.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def placed(line: Line, sure: float = SURE, book: dict[str, float] | None = None):
    """(how sure, the word, the doing, the place), the surest first."""
    book = weights() if book is None else book
    if not book or len(line.words) > _MOST:
        return []
    found = []
    for at, one in enumerate(line.looks):
        if not one.thing:
            continue
        told = sorted(((sum(book.get(s, 0.0) for s in signs), place or (-1, ""))
                       for place, signs in ways(line, at)), reverse=True)
        if len(told) > 1 and told[0][1][0] >= 0 and told[0][0] - told[1][0] >= sure and not (
                told[0][1][1] == WHO and one.named and not _goes(
                    one.named, line.looks[told[0][1][0]].doing)):
            found.append((told[0][0] - told[1][0], at, *told[0][1]))
    kept: list[tuple] = []
    for one in sorted(found, reverse=True):
        _, at, to, place = one
        if place != ELSE and any(t == to and p == place and not any(
                line.looks[x].part == "conjunction" or line.low[x] == ","
                for x in range(min(at, a), max(at, a))) for _, a, t, p in kept):
            continue  # (two do it only where they are joined)
        kept.append(one)
    return kept


def left_without_a_place(text: str) -> tuple[str, ...]:
    """The words of the line that found no doing and no word to go with."""
    line = seen(text)
    had = {at for _, at, _, _ in placed(line)}
    return tuple(line.words[i] for i, one in enumerate(line.looks) if one.thing and i not in had)


def _of_it(line: Line, at: int, had) -> int:
    """How far goes what is told of the word right after it («природа этого явления»)."""
    end = at
    for x in range(at + 1, len(line.looks)):
        one = line.looks[x]
        if one.part in {"adjective", "participle"} and "genitive" in one.cases:
            continue
        if not one.thing or x in had or "genitive" not in one.cases:
            break
        end = x
    return end


def _plain(line: Line, to: int, own, had) -> tuple[str, set[int]]:
    """The doing with what is at it, each with its small word and what describes it, in the order
    they were said."""
    doings, taken = [to], set()
    after = next((x for x in line.doings if x > to), None)
    if after is not None and line.looks[after].doing.kind == "infinitive" and not any(
            not line.low[x][0].isalnum() for x in range(to, after)):
        doings.append(after)  # («могли разместиться»: one is told by the other)
        own = [*own, *(one for one in had.values() if one[2] == after)]
    for doing in doings:
        taken.add(doing)
        for x in range(doing - 1, max(-1, doing - 3), -1):
            if line.looks[x].part == "particle":
                taken.add(x)  # («не», «бы» turn what is told, so they are never left out)
    for _, at, _, _ in own:
        small = brought_by(line, at)
        first = at if small is None else small
        while small is None and first and line.looks[first - 1].part == "adjective" and (
                line.looks[first - 1].cases & line.looks[at].cases):
            first -= 1
        taken |= set(range(first, _of_it(line, at, had) + 1))
    said = " ".join(line.words[i] for i in sorted(taken))
    return said[:1].upper() + said[1:] + ".", taken


def _is_told(line: Line, to: int, told: frozenset[str]) -> bool:
    return bool({line.low[to], line.looks[to].doing.lemma} & told)


def read(text: str, whole: Callable[[str], tuple[ClauseThought, ...]],
         told_already: frozenset[str] = frozenset()) -> tuple[ClauseThought, ...]:
    """What each doing of the line tells, with those who found their place at it; a doing that is
    ``told_already`` is left alone."""
    from debilgi.language.leading_in import asking_words
    from debilgi.language.loose_reading import LOOSE
    from debilgi.language.parted import _BOUND, _turns
    from debilgi.language.unread_parts import _holding, sentences_of

    if "?" in text or not weights():
        return ()
    told: list[ClauseThought] = []
    for sentence in sentences_of(text):
        line = seen(sentence)
        if all(_is_told(line, to, told_already) for to in line.doings) or _turns(sentence):
            continue  # (what hangs on «если» is told by no piece alone)
        found = placed(line)
        had = {one[1]: one for one in found}
        here, heard = [], set()
        for to in line.doings:
            own = [one for one in found if one[2] == to]
            if _is_told(line, to, told_already) or not own or line.looks[to].doing.kind in {
                    "gerund", "infinitive"}:
                continue
            start = max((x + 1 for x in range(to) if not line.low[x][0].isalnum()), default=0)
            end = min((x for x in range(to, len(line.low)) if not line.low[x][0].isalnum()),
                      default=len(line.low))
            if not any(place == WHO for *_, place in own) and any(
                    x not in had and "nominative" in line.looks[x].cases or line.looks[
                        x].part == "mark" for x in range(start, end) if line.looks[x].thing
                    or line.looks[x].part == "mark"):
                continue  # (who does it was said, and was not found)
            thoughts: tuple[ClauseThought, ...] = ()
            while own and not thoughts:  # (without the least sure, where all are not taken)
                said, taken = _plain(line, to, own, had)
                thoughts = whole(said)
                own = own[:-1] if len(own) > 1 and own[-1][3] != WHO else []
            turned = bool(set(line.low[start:to]) & _BOUND)
            lost = [x for x in range(start, end) if x not in taken]
            if any(line.low[x][0].isdigit() or line.low[x] in asking_words() and x > start
                   or line.looks[x].thing and any(t.negated for t in thoughts) for x in lost):
                continue  # («не сломал ветку» is not «не сломал», nor is a number a trifle, and
                # «знаешь сколько» tells of no one who knows)
            heard |= taken if thoughts else set()
            here += [replace(t, evidence=(*t.evidence, "guess", LOOSE, PLACES), clause_kind=(
                "content" if turned else t.clause_kind)) for t in thoughts
                if t.clause_kind == "statement"]
        # what found no place is not passed over: it stays with what is told, word for word
        if any(line.low[i][0].isdigit() for i in range(len(line.low)) if i not in heard
               and line.low[i] not in told_already):
            continue
        left = " ".join(w for i, w in enumerate(line.words) if i not in heard
                        and w[0].isalnum() and w.casefold() not in told_already)
        told += [_holding(t, [left]) for t in here] if left else here
    return tuple(dict.fromkeys(told))


def told_whole(thoughts) -> tuple[ClauseThought, ...]:
    """Those of the thoughts that hold all their line tells."""
    return tuple(t for t in thoughts if PLACES not in t.evidence)


__all__ = ["PLACES", "SURE", "left_without_a_place", "placed", "read", "seen", "told_whole", "ways"]
