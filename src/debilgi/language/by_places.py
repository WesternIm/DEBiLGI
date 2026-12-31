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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme
from debilgi.language.tokenizer import is_sign, pieces_as_written

_BOOKS = Path(__file__).resolve().parents[3] / "books"
PLACES = "by_places"  # (evidence)
SURE = 8.0
_THING = frozenset({"noun", "pronoun", "proper_noun", "number", "abbreviation"})
_DOES = frozenset({"verb", "predicate", "participle", "adjective"})
_TELLS_MORE = frozenset({"adjective", "participle", "number", "pronoun", "adverb"})
WHO, WHAT, ELSE = "s", "o", "x"
_MOST = 110  # words of a line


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
        part = "number" if word[0].isdigit() else "sign" if is_sign(word) else (
            "address" if len(word) > 1 and word[0] in "@<" else "mark")
        return Look(part, frozenset(), frozenset(), None, None)
    if len(word) > 1 and word[1] == ".":
        return Look("short", frozenset(), frozenset(), None, None)
    if "://" in word:
        return Look("address", frozenset(), frozenset(), None, None)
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
    words = pieces_as_written(text)
    low = tuple(w.casefold() for w in words)
    looks = _in_rows(low, tuple(
        _as_name(look(w)) if i and words[i][0].isupper() and words[i - 1] not in _STARTS
        else look(w) for i, w in enumerate(low)))
    return Line(words, low, looks, tuple(i for i, one in enumerate(looks) if one.doing))


_STARTS = frozenset(".!?…:«\"“—–-")


def _as_name(one: Look) -> Look:
    """«Из работ Рамсея»: with a capital inside a line it is a name, and no doing."""
    return replace(one, part="noun", doing=None) if one.doing is not None and one.cases else one


def _in_rows(low: Sequence[str], looks: tuple[Look, ...]) -> tuple[Look, ...]:
    """«Из учеников Рихтера, Леонарда Майера и других»: what stands in one row stands in one case, so
    «Леонарда» there is no name of one who does it."""
    done, at = list(looks), 0
    while at < len(looks):
        row, x, last = [], at, False
        while x < len(looks):
            size = x
            while x < len(looks) and x - size < 4 and looks[x].cases and looks[x].doing is None:
                x += 1
            if x == size:
                break
            row.append((size, x))
            if last or x >= len(looks):
                break
            if looks[x].part == "conjunction":
                last = True
            elif low[x] != ",":
                break
            x += 1
        if last and len(row) > 2:
            # (the first may begin with what the row hangs on: its last word is of the row)
            ends = [looks[row[0][1] - 1], *(looks[a] for a, _ in row[1:])]
            shared = frozenset.intersection(*(one.cases for one in ends))
            for a in (row[0][1] - 1, *(a for a, _ in row[1:])) if shared else ():
                one = looks[a]
                done[a] = replace(one, cases=shared, named=(
                    one.named if "nominative" in shared else frozenset()))
        at = max(at + 1, row[0][1] if row else at + 1)
    return tuple(done)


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


def _is_word(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return not word[0].isalpha() or DEFAULT_MORPHOLOGY.knows(word)


def everyone(line: Line):
    """``placed``, and those the line held together puts surely at a doing (``held_together``);
    a word it surely puts elsewhere has no place there."""
    from debilgi.language.held_together import SURE as KNOWN
    from debilgi.language.held_together import ties

    book = weights()
    known = {t.word: t.goes_with for t in ties(line) if t.ahead >= KNOWN}
    kept = [one for one in placed(line) if known.get(one[1], one[2]) == one[2] or (
        line.looks[known[one[1]]].doing is None and one[3] == ELSE and known[one[1]] < 0)]
    had = {one[1] for one in kept}
    if any(one.thing and not (x and line.words[x][:1].isupper()) and not _is_word(line.low[x])
           for x, one in enumerate(line.looks)):
        return kept  # (a slip is to be mended first)
    broken = set()
    for at, to in known.items():
        one = line.looks[at]
        if at in had or to < 0 or not one.thing or line.looks[to].doing is None:
            continue
        doing, bare = line.looks[to].doing, brought_by(line, at) is None
        if bare and "genitive" in one.cases and "nominative" not in one.cases and (
                to and line.low[to - 1] == "не"):
            continue  # («врача не оказалось»: it is not there, and does nothing)
        for _, place in sorted(((sum(book.get(s, 0.0) for s in signs), place[1])
                                for place, signs in ways(line, at) if place and place[0] == to),
                               reverse=True):
            if (place == WHO or bare and doing.kind == "short") and one.named and not _goes(
                    one.named, doing):
                broken.add(to)  # («мне нужна билет»: it does not hold together)
                break
            if place == ELSE or not any(t == to and q == place for *_, t, q in kept):
                kept.append((0.0, at, to, place))
                break
    return [one for one in kept if one[0] or one[2] not in broken]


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


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    """What the place of a word brought by such a small word, or standing in such a form, is
    called: as it was in the lines read with no doubt."""
    try:
        return json.loads((_BOOKS / "place_names.ru.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _word_of(reading, surface: str) -> ConceptLexeme:
    kept = ("animacy", "aspect", "case", "gender", "mood", "number", "person", "tense")
    features = reading.features()
    return ConceptLexeme(reading.lemma, surface, reading.part_of_speech, tuple(
        (k, features[k]) for k in kept if features.get(k)))


def _no_one_named(does) -> ConceptArgument:
    """Who does it where nobody said who: the one the form of the doing shows, or someone."""
    from debilgi.language.semantic_graph import UNNAMED

    number = does.number or "plural"
    said = {("first", "singular"): "я", ("first", "plural"): "мы", ("second", "singular"): "ты",
            ("second", "plural"): "вы"}.get((does.person, number))
    if said:
        return ConceptArgument(ConceptLexeme(said, said, "pronoun", (
            ("case", "nominative"), ("number", number), ("person", does.person))),
            grammatical_case="nominative")
    return ConceptArgument(ConceptLexeme(UNNAMED, "", "pronoun", (
        ("case", "nominative"), ("elided", "true"), ("number", number), ("person", "third"),
        ("unnamed", "true"))), grammatical_case="nominative")


def _made(line: Line, to: int, own, had, perspective: str) -> tuple[ClauseThought, set[int]] | None:
    """The thought put together of the places themselves, where the strict reader took no such
    line: the doing, who does it, and what else found its place there."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import (
        SemanticDependency,
        SemanticTime,
    )
    from debilgi.language.semantic_graph import turned_thought

    def read_as(at: int, fits):
        return next((r for r in DEFAULT_MORPHOLOGY.parse_word(line.low[at]) if fits(r)), None)

    wanted = line.looks[to].doing.kind == "infinitive"
    does = read_as(to, lambda r: "INFN" in r.grammemes if wanted else (
        r.part_of_speech == "verb" and r.mood == "indicative"))
    if does is None or line.looks[to].doing.kind not in {"told", "infinitive"}:
        return None
    if {"бы", "б", "ли"} & set(line.low):
        return None  # (it is not told as so)
    taken, places = {to}, []
    after = next((x for x in line.doings if x > to), None)
    inner = after is not None and line.looks[after].doing.kind == "infinitive" and all(
        line.low[x][0].isalnum() for x in range(to, after))
    if inner:
        told = read_as(after, lambda r: "INFN" in r.grammemes)
        places.append((after, "action_complement", None, None, told))
        own = [*own, *(one for one in had.values() if one[2] == after)]
    names = _names()
    for _, at, _, place in own:
        brought = brought_by(line, at)
        by = None if brought is None else line.low[brought]
        case = "nominative" if place == WHO else "accusative" if place == WHAT else None
        asked = DEFAULT_MORPHOLOGY.expected_cases(by) if by else ()
        told = read_as(at, lambda r, case=case, asked=asked: r.part_of_speech in _THING and (
            r.case == case if case else not asked or r.case in asked)) or read_as(
                at, lambda r: r.part_of_speech in _THING)
        if told is None:
            continue
        role = {WHO: "subject", WHAT: "direct_object"}.get(place) or names.get(
            by or f"={told.case}")
        if role is None or role in {"subject", "direct_object"} and any(
                r == role for _, r, *_ in places):
            continue
        places.append((at, role, by, brought, told))
    if not places:
        return None
    made = []
    if not any(role == "subject" for _, role, *_ in places):
        if not wanted and (does.lemma == "быть" or any(
                line.looks[x].part in {"adjective", "participle"} and "nominative" in line.looks[
                    x].cases for x in range(len(line.low)))):
            return None  # («больной не спал»: who it was is said, and by no thing-word)
        if any(told.lemma == _no_one_named(does).head.lemma for *_, told in places):
            return None  # (to oneself is «себе»)
        made.append(SemanticDependency("subject", _no_one_named(does)))
    for at, role, by, brought, told in sorted(places, key=lambda one: one[0]):
        taken |= {at} | ({brought} if brought is not None else set())
        like = []
        for x in range(at - 1, -1, -1):
            how = read_as(x, lambda r, told=told: r.part_of_speech in {"adjective", "participle"}
                          and r.case == told.case) if line.looks[x].part in {
                              "adjective", "participle"} else None
            if how is None:
                break
            like.insert(0, _word_of(how, line.low[x]))
            taken.add(x)
        if any(not DEFAULT_MORPHOLOGY.knows(line.low[x]) and not (x and line.words[x][
                :1].isupper()) for x in (at, to)):
            return None  # («кортошку»: a slip, to be mended first)
        made.append(SemanticDependency(role, ConceptArgument(
            _word_of(told, line.words[at] if line.words[at][:1].isupper() and at else line.low[at]),
            tuple(like), by, told.case)))
    denied = to > 0 and line.low[to - 1] == "не"
    if denied:
        taken.add(to - 1)
    thought = ClauseThought(
        _word_of(does, line.low[to]), tuple(made), negated=denied, confidence=0.6,
        clause_kind="content" if wanted else "statement",
        semantic_time=SemanticTime(tense=does.tense))
    return (turned_thought(thought) if perspective == "user" else thought), taken


@lru_cache(maxsize=4096)
def _agree(like: str, thing: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    one, other = ({(r.case, r.number) for r in DEFAULT_MORPHOLOGY.parse_word(w) if r.case}
                  for w in (like, thing))
    return not one or not other or bool(one & other)


def _is_told(line: Line, to: int, told: frozenset[str]) -> bool:
    return bool({line.low[to], line.looks[to].doing.lemma} & told)


def read(text: str, whole: Callable[[str], tuple[ClauseThought, ...]],
         told_already: frozenset[str] = frozenset(),
         perspective: str = "user") -> tuple[ClauseThought, ...]:
    """What each doing of the line tells, with those who found their place at it; a doing that is
    ``told_already`` is left alone."""
    from debilgi.language.leading_in import asking_words
    from debilgi.language.loose_reading import LOOSE
    from debilgi.language.parted import _BOUND, _turns
    from debilgi.language.unread_parts import holding, sentences_of

    if "?" in text or not weights():
        return ()
    told: list[ClauseThought] = []
    for sentence in sentences_of(text):
        line = seen(sentence)
        if _turns(sentence):
            continue  # (what hangs on «если» is told by no piece alone)
        found = everyone(line)
        had = {one[1]: one for one in found}
        here, heard = [], set()
        # («могли разместиться»: told with the doing before it)
        with_another = {b for a, b in pairwise(line.doings) if line.looks[
            b].doing.kind == "infinitive" and line.looks[a].doing.kind in {"told", "infinitive"}
            and all(line.low[x][0].isalnum() for x in range(a, b))}
        for to in line.doings:
            own = [one for one in found if one[2] == to]
            again = _is_told(line, to, told_already)
            wanted = line.looks[to].doing.kind == "infinitive"
            if not own or all(line.low[at] in told_already or again and line.looks[
                    at].part == "pronoun" for _, at, *_ in own) or (
                    line.looks[to].doing.kind == "gerund" or to in with_another):
                continue
            if any(line.looks[x].part in {"adjective", "participle"} and not _agree(
                    line.low[x], line.low[at]) for _, at, *_ in own
                    for x in range(brought_by(line, at) or at, at)):
                continue  # («с перебитым хребтами»: one of them is a slip)
            if wanted and (any(line.looks[x].doing.kind == "state" for x in line.doings)
                           or to and line.looks[to - 1].part == "adverb"):
                continue  # («дома нужно убрать»: it is told with what is said of it)
            start = max((x + 1 for x in range(to) if not line.low[x][0].isalnum()), default=0)
            end = min((x for x in range(to, len(line.low)) if not line.low[x][0].isalnum()),
                      default=len(line.low))
            if not wanted and not any(
                    place == WHO for *_, place in own) and any(
                    x not in had and "nominative" in line.looks[x].cases or line.looks[
                        x].part == "mark" for x in range(start, end) if line.looks[x].thing
                    or line.looks[x].part == "mark"):
                continue  # (who does it was said, and was not found)
            thoughts: tuple[ClauseThought, ...] = ()
            most, taken = own, set()
            # (without the least sure, where all are not taken)
            while own and not thoughts and not again and not wanted:
                said, taken = _plain(line, to, own, had)
                thoughts = whole(said)
                own = own[:-1] if len(own) > 1 and own[-1][3] != WHO else []
            held = sum(len(t.dependencies) for t in thoughts)
            if (not thoughts or len(most) > held) and (
                    made := _made(line, to, most, had, perspective)) is not None:
                thoughts, taken = (made[0],), made[1]
            turned = bool(set(line.low[start:to]) & _BOUND)
            lost = [x for x in range(start, end) if x not in taken]
            if any(line.low[x][0].isdigit() or line.low[x] in asking_words() and x > start
                   or line.looks[x].thing and any(t.negated for t in thoughts) for x in lost):
                continue  # («не сломал ветку» is not «не сломал», nor is a number a trifle, and
                # «знаешь сколько» tells of no one who knows)
            heard |= taken if thoughts else set()
            here += [replace(t, evidence=(*t.evidence, "guess", LOOSE, PLACES), clause_kind=(
                "content" if turned else t.clause_kind)) for t in thoughts
                if t.clause_kind in {"statement", "content"}]
        # what found no place is not passed over: it stays with what is told, word for word
        if any(line.low[i][0].isdigit() for i in range(len(line.low)) if i not in heard
               and line.low[i] not in told_already):
            continue
        left = " ".join(w for i, w in enumerate(line.words) if i not in heard
                        and w[0].isalnum() and w.casefold() not in told_already)
        told += [holding(t, [left]) for t in here] if left else here
    return tuple(dict.fromkeys(told))


def told_whole(thoughts) -> tuple[ClauseThought, ...]:
    """Those of the thoughts that hold all their line tells."""
    return tuple(t for t in thoughts if PLACES not in t.evidence)


__all__ = ["PLACES", "SURE", "left_without_a_place", "placed", "read", "seen", "told_whole", "ways"]
