"""Who «он», «её», «ими» is: one of those named before, picked by hints whose worth is learnt
(``DEBILGI_THOUGHT_WHO_IT_IS``).

What lights it: a word that stands for someone, with those before it who fit by gender and number.
What it takes: the text as it is written, no thought. What it gives: for each such word the one
meant, where that one was named, and how far it may be trusted. The worth of the hints is learnt on
news where people marked who is who (``scripts/offline/learnt/who_it_is.py``)."""
from __future__ import annotations

import bisect
import gzip
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

BOOK = Path(__file__).resolve().parents[3] / "books" / "who_it_is.ru.json.gz"
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|[.!?…]+|[«»\"—,;:()]")
_CASES = ("nominative", "genitive", "dative", "accusative", "instrumental", "prepositional")
_FORMS = {"masculine": "он его ему его им нём", "feminine": "она её ей её ею ней",
          "plural": "они их им их ими них"}
_AFTER = {"него": ("masculine", 1), "нему": ("masculine", 2), "ним": ("masculine", 4),
          "нем": ("masculine", 5), "неё": ("feminine", 1), "нее": ("feminine", 1),
          "нею": ("feminine", 4), "ее": ("feminine", 3), "ними": ("plural", 4)}
STANDS = {word: (kind, _CASES[n]) for kind, words in _FORMS.items()
          for n, word in reversed([*enumerate(words.split())]) if (kind, word) != ("plural", "им")}
STANDS |= {word: (kind, _CASES[n]) for word, (kind, n) in _AFTER.items()}
_WHOSE = frozenset({"его", "её", "ее", "их"})
PLAIN = .6  # (from here on he takes it that it is so)
_BACK, _MOST, _AHEAD = 5, 14, 45
_NOT_A_THING = frozenset({"particle", "conjunction", "preposition", "adverb", "predicate",
                          "pronoun"})


@dataclass(frozen=True, slots=True)
class Form:
    lemma: str
    kind: str | None  # its gender, or plural
    case: str | None
    alive: bool | None  # None: it is itself a word that stands for someone


@dataclass(frozen=True, slots=True)
class Look:
    part: str
    things: tuple[Form, ...]
    does: bool


@dataclass(frozen=True, slots=True)
class Word:
    start: int
    end: int
    text: str
    line: int
    quoted: bool
    mark: str  # "w": a word, ".": a stop, ",": another mark


@dataclass(slots=True)
class One:
    """One named before who could be meant."""

    at: int
    lemma: str
    forms: list[Form]
    times: int = 1

    @property
    def stands(self) -> bool:
        return self.forms[0].alive is None


@dataclass(frozen=True, slots=True)
class Meant:
    start: int
    end: int
    word: str
    who: str  # its lemma
    named: tuple[int, int]  # where it was named last by its name
    trust: float
    whose: bool = False  # («его сестра»)


@lru_cache(maxsize=1 << 15)
def look(word: str) -> Look:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    reads = DEFAULT_MORPHOLOGY.parse_word(word)
    if not reads:
        return Look("", (), False)
    whole = sum(r.score for r in reads) or 1.0
    best = reads[0]
    things = () if any(r.part_of_speech in _NOT_A_THING for r in reads) else tuple(
        Form(r.lemma, "plural" if r.number == "plural" else r.gender, r.case,
             r.animacy == "animate") for r in reads
        if r.part_of_speech in {"noun", "proper_noun"} and r.score > .05 * whole)
    first = best.part_of_speech in {"noun", "proper_noun"}
    if things and not first and max(r.score for r in reads if r.part_of_speech in {
            "noun", "proper_noun"}) <= .3 * whole:
        things = ()
    return Look(best.part_of_speech or "", things, best.part_of_speech in {
        "verb", "gerund"} or "PRTS" in best.grammemes)


@lru_cache(maxsize=512)
def _hung(line: str) -> dict[int, int]:
    """Where each word of the line begins → where the doing it hangs on straight begins."""
    from debilgi.language import by_places, held_together

    seen = by_places.seen(line)
    starts, at = [], 0
    for word in seen.words:
        at = max(at, line.find(word, at))
        starts.append(at)
    told = {}
    for tie in held_together.ties(seen):
        up = tie.goes_with
        if up >= 0 and seen.looks[up].part == "preposition":
            continue
        if up >= 0 and seen.looks[up].doing is not None:
            told[starts[tie.word]] = starts[up]
    return told


def words_of(text: str) -> list[Word]:
    told, line, deep = [], 0, 0
    for found in _WORD.finditer(text):
        said = found[0]
        if said[0] in ".!?…":
            told.append(Word(found.start(), found.end(), said, line, deep > 0, "."))
            line += 1
            continue
        deep = max(0, deep + (said == "«") - (said == "»"))
        told.append(Word(found.start(), found.end(), said, line, deep > 0,
                         "w" if said[0].isalpha() else ","))
    return told


class Text:
    """A text with those named in it; one under several names («директор Роман Вильфанд») is one."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._doings: dict[int, dict[int, int]] = {}
        self.words = words_of(text)
        self._line_starts: dict[int, int] = {}
        for w in self.words:
            self._line_starts.setdefault(w.line, w.start)
        self.low = [w.text.casefold() for w in self.words]
        self.looks = [look(low) if w.mark == "w" else Look("", (), False)
                      for w, low in zip(self.words, self.low, strict=True)]
        self.starts = [w.start for w in self.words]
        self.held: Mapping[int, str] = {}
        self._up: dict[str, str] = {}
        for at in range(len(self.words) - 1):
            a, b = self.words[at], self.words[at + 1]
            if a.mark == b.mark == "w" and a.line == b.line and b.text[0].isupper():
                agree = [(p, q) for p in self.looks[at].things for q in self.looks[
                    at + 1].things if p.kind == q.kind != "plural" and p.case == q.case]
                if not agree:
                    # («врач Ирина Орлова»: what she is called by her work has a kind of its own)
                    agree = [(replace(p, kind=q.kind), q) for p in self.looks[at].things
                             for q in self.looks[at + 1].things if p.alive and p.case == q.case
                             and "plural" not in {p.kind, q.kind} and q.alive]
                same = agree[0] if agree else None
                if same and (a.text[0].isupper() or same[0].alive):
                    one, other = self.name(same[0].lemma), self.name(same[1].lemma)
                    if one != other:
                        self._up[one] = other
                    # («Павла Тихонова»: beside him «Тихонова» is no woman)
                    self.looks[at] = replace(self.looks[at], things=tuple(
                        dict.fromkeys(p for p, _ in agree)))
                    self.looks[at + 1] = replace(self.looks[at + 1], things=tuple(
                        dict.fromkeys(q for _, q in agree)))

    def doing_of(self, at: int) -> int | None:
        """The doing the word at this place hangs on, as the learnt ties of its line hold it: they
        know what is said beside what, which nothing here does."""
        line = self.words[at].line
        if line not in self._doings:
            here = [n for n, w in enumerate(self.words) if w.line == line]
            text = self._text[self.words[here[0]].start:self.words[here[-1]].end]
            self._doings[line] = _hung(text)
        return self._doings[line].get(self.words[at].start - self._line_starts[line])

    def name(self, lemma: str) -> str:
        while lemma in self._up:
            lemma = self._up[lemma]
        return lemma

    def _begins(self, at: int) -> int:
        while at and self.words[at - 1].line == self.words[at].line:
            at -= 1
        return at

    def stands(self) -> Iterator[int]:
        return (at for at, low in enumerate(self.low) if low in STANDS)

    def before(self, at: int, held: Mapping[int, str]) -> list[One]:
        """Those named before who fit; the same one named again counts once."""
        self.held = held
        kind = STANDS[self.low[at]][0]
        told: list[One] = []
        seen: dict[str, One] = {}
        for back in range(at - 1, -1, -1):
            word = self.words[back]
            if word.mark != "w":
                continue
            if self.words[at].line - word.line > _BACK:
                break
            if back in held and STANDS[self.low[back]][0] == kind:
                forms = [Form(self.name(held[back]), kind, STANDS[self.low[back]][1], None)]
            else:
                forms = [f for f in self.looks[back].things if f.kind == kind]
            if not forms:
                continue
            who = self.name(forms[0].lemma)
            if who in seen:
                seen[who].times += 1
                continue
            seen[who] = One(back, who, forms)
            told.append(seen[who])
            if len(told) >= _MOST:
                break
        return told

    def whose(self, at: int) -> bool:
        return self.low[at] in _WHOSE and at + 1 < len(self.words) and self.looks[at + 1].part in {
            "noun", "proper_noun", "adjective"}

    def hints(self, at: int, one: One, rank: int) -> list[str]:
        words, looks, there = self.words, self.looks, one.at
        case = STANDS[self.low[at]][1]
        far = min(words[at].line - words[there].line, 4)
        cases = {f.case for f in one.forms}
        does, alive = "nominative" in cases, one.forms[0].alive
        prior = next((k for k in range(there - 1, max(-1, there - 4), -1)
                      if words[k].mark == "w"), None)
        beside = "^" if prior is None else looks[prior].part
        first = not any(words[k].line == words[there].line and looks[k].things
                        for k in range(max(0, there - 12), there))
        whose = self.whose(at)
        way = "whose" if whose else case
        done = sum(looks[k].does for k in range(there + 1, at)) if far == 0 else 9
        large = words[there].text[0].isupper() and there > 0 and words[there - 1].mark != "."
        stands = one.stands
        alike = stands and STANDS[self.low[there]][1] == case
        after = "no"
        for k in range(at + 1, min(len(words), at + _AHEAD)):
            if words[k].line > words[at].line + 1:
                break
            if any(self.name(f.lemma) == one.lemma for f in looks[k].things):
                doings = sum(looks[n].does for n in range(at + 1, k))
                after = "next" if words[k].line != words[at].line else (
                    "here" if doings < 2 else "line")
                break
        beside_it = "apart"  # («она подарила ей»: both hang on one doing)
        if not whose:
            for k in range(at - 1, self._begins(at) - 1, -1):
                if (self.low[k] in STANDS and self.held.get(k) == one.lemma) or any(
                        self.name(f.lemma) == one.lemma for f in looks[k].things):
                    on = self.doing_of(at)
                    if on is not None and on == self.doing_of(k):
                        # (over a mark the ties are less to be relied on)
                        beside_it = "over a mark" if any(
                            words[n].mark == "," for n in range(k + 1, at)) else "together"
                    break
        near, often = min(rank, 3), min(one.times, 4)
        return [
            f"beside|{beside_it}", f"beside_as|{beside_it}|{stands}|{near}",
            f"after|{after}|{case == 'nominative'}|{whose}", f"done|{min(done, 3)}|{does}|{way}",
            f"stands|{stands}|{near}|{far}|{alike}", f"far|{far}|{does}|{way == 'nominative'}",
            f"rank|{min(rank, 6)}", f"case|{way}|{'/'.join(sorted(map(str, cases)))}",
            f"alive|{alive}|{way}", f"prep|{beside == 'preposition'}|{does}",
            f"first|{first}|{far}", f"often|{often}", f"does|{done > 0}|{far == 0}|{way}",
            f"large|{large}|{alive}",
            f"under|{beside in {'noun', 'proper_noun'} and 'genitive' in cases}",
            f"quoted|{words[at].quoted}|{words[there].quoted}|{far == 0}",
            f"long|{min(at - there, 40) // 5}", f"rank_does|{min(rank, 4)}|{does}|{min(often, 3)}",
            f"rank_stands|{near}|{stands}|{large}", f"cases|{way}|{one.forms[0].case}|{far}",
            f"rank_alive|{alive}|{min(rank, 4)}|{way}", f"rank_first|{near}|{first}|{does}|{far}"]


@lru_cache(maxsize=1)
def book() -> tuple[dict[str, float], list[float]] | None:
    if not BOOK.exists():
        return None
    told = json.loads(gzip.decompress(BOOK.read_bytes()))
    return told["worth"], told["trust"]


def shares(text: Text, at: int, those: list[One], worth: Mapping[str, float]) -> list[float]:
    """How likely each of those is meant, one against another."""
    sums = [sum(worth.get(h, 0.0) for h in text.hints(at, one, n)) for n, one in enumerate(those)]
    top = max(sums)
    raised = [math.exp(s - top) for s in sums]
    return [r / sum(raised) for r in raised]


@lru_cache(maxsize=256)
def meant(text: str, other_from: int | None = None) -> tuple[Meant, ...]:
    """Each word of the text that stands for someone, with the one meant; from ``other_from`` on
    the second likely one is taken instead."""
    known = book()
    if known is None:
        return ()
    worth, trust = known
    here, held, found = Text(text), {}, []
    names: dict[str, list[int]] = {}
    for at in range(len(here.words)):
        if here.low[at] not in STANDS:
            for form in here.looks[at].things[:1]:
                names.setdefault(here.name(form.lemma), []).append(at)
            continue
        those = here.before(at, held)
        if not those:
            continue
        likely = shares(here, at, those, worth)
        best = max(range(len(those)), key=likely.__getitem__)
        if other_from is not None and here.words[at].start >= other_from:
            rest = [i for i, one in enumerate(those) if one.lemma != those[best].lemma]
            if not rest:
                continue
            best = max(rest, key=likely.__getitem__)
        held[at] = who = those[best].lemma
        places = names.get(who, [those[best].at])
        named = places[max(0, bisect.bisect_left(places, at) - 1)]
        sure = trust[min(len(trust) - 1, int(likely[best] * len(trust)))]
        found.append(Meant(here.words[at].start, here.words[at].end, here.words[at].text, who,
                           (here.words[named].start, here.words[named].end), sure, here.whose(at)))
    return tuple(found)


def with_the_names(text: str, least: float = 0.0) -> list[tuple[str, str, tuple[Meant, ...]]]:
    """Each sentence that has «он» in it, the same with the name in its place («Там он женился» →
    «Там Иванов женился»), and those put there. Whose it is («его сестра») is left as it is said."""
    from debilgi.language.unread_parts import sentences_of, set_right

    told, start, text = [], 0, set_right(text)
    for line in sentences_of(text):
        begin = text.find(line, start)
        if begin < 0:
            continue
        start = begin + len(line)
        put, said = [], line
        for one in reversed([m for m in meant(text) if begin <= m.start < start]):
            if one.trust < least or one.whose:
                continue
            name, form = text[slice(*one.named)], _in_place(text, one)
            if form is None:
                continue
            form = form.capitalize() if name[0].isupper() or one.start == begin else form
            said = said[:one.start - begin] + form + said[one.end - begin:]
            put.append(one)
        if put:
            told.append((line, said, tuple(reversed(put))))
    return told


def _in_place(text: str, one: Meant) -> str | None:
    """The name of the one meant, in the form its «он» stands in («их кости» → «пингвинов»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    kind, case = STANDS[one.word.casefold()]
    name = text[slice(*one.named)]
    as_one = {"number": "plural"} if kind == "plural" else {
        "number": "singular", "gender": kind}  # («Сорокина» of a man is «Сорокин»)
    case = "genitive" if one.whose else case
    return DEFAULT_MORPHOLOGY.inflect(name, case=case, **as_one) or DEFAULT_MORPHOLOGY.inflect(
        name, case=case, number=as_one["number"])


def asked_of(question: str, before: Sequence[str], *, other: bool = False) -> str:
    """The question with a name for each «он» in it, by what was spoken of last («На что похожи
    их кости?» → «… пингвинов кости?»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.unread_parts import sentences_of

    if not any(word.casefold() in STANDS for word in _WORD.findall(question)):
        return question
    last = [line for text in before[-_BACK - 1:] for line in sentences_of(text) if line][-_BACK:]
    talk = " ".join(line if line[-1:] in ".!?…" else line + "." for line in last)
    text, start = f"{talk} {question}", len(talk) + 1
    said = question
    for one in reversed([m for m in meant(text, start if other else None) if m.start >= start]):
        kind = STANDS[one.word.casefold()][0]
        if any(form.kind == kind for word in _WORD.findall(text[start:one.start])
               for form in look(word.casefold()).things):
            continue  # («учеников старого мастера и его сына»: it is of the question itself)
        if one.named[0] < start and (name := _in_place(text, one)) is not None:
            named = DEFAULT_MORPHOLOGY.parse_word(text[slice(*one.named)].casefold())
            if named and named[0].part_of_speech != "proper_noun":
                name = name.lower()
            said = said[:one.start - start] + name + said[one.end - start:]
    return said


def with_names(lines: Sequence[str], texts: Sequence[str], least: float = 0.0) -> list[str]:
    """Each line with the names of those it only points at, for looking what it is told of."""
    told = list(lines)
    for text in texts:
        for one in meant(text):
            if one.trust < least:
                continue
            for n, line in enumerate(lines):
                start = text.find(line)
                if 0 <= start <= one.start < start + len(line) and not (
                        start <= one.named[0] < start + len(line)):
                    told[n] += " " + text[slice(*one.named)]
    return told


__all__ = ["STANDS", "Meant", "One", "Text", "asked_of", "book", "meant", "shares", "with_names",
           "with_the_names"]
