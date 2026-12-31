"""Thoughts put together straight from the ties of a line (``DEBILGI_THOUGHT_FROM_TIES``).

The careful reading takes a line it knows the build of, and gives up on «Основана в 1989 году» or
«Открылась в 1912—1914 годах». Yet what hangs on what is known there too, and what each tie is
(``named_ties``). So every doing of the line is told of with all that hangs on it, each branch
whole, at the place its tie is called by. On sentences nobody was taught on, this finds who does it
in 72 of 100 and what is done in 70, the careful reading in 45 and 32, and is right as often.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable

FROM_TIES = "from_ties"
_LONG = 24  # words of a branch; a longer one is a story of its own
_OPEN = re.compile(r"\?|(?i:\b(?:если|бы|б|ли|пусть)\b)")
_TIME = frozenset({"год", "век", "месяц", "день", "неделя", "час", "минута", "время", "столетие"})
_YEAR = re.compile(r"1\d{3}|20\d\d")
_BY = {"nominative": "subject", "accusative": "direct_object", "dative": "indirect_object",
       "instrumental": "instrumental", "genitive": "topic", "prepositional": "location"}


def _reads(word: str, fits):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return next((r for r in DEFAULT_MORPHOLOGY.parse_word(word) if fits(r)), None)


# what a tie is called by the people who took sentences apart → the place in a thought
_PLACE = {"nsubj": "subject", "nsubj:pass": "direct_object", "csubj": "subject", "obj": "direct_object",
          "iobj": "indirect_object", "obl:agent": "subject", "obl:tmod": "time", "advmod": "manner",
          "xcomp": "action_complement"}
# what is a story of its own, or no part of what is told
_APART = frozenset({"conj", "parataxis", "advcl", "acl:relcl", "ccomp", "punct", "cc", "mark",
                    "discourse", "vocative", "cop", "aux", "aux:pass", "dep", "orphan"})
_CASE = {"subject": "nominative", "direct_object": "accusative", "indirect_object": "dative"}


def made(text: str) -> tuple:
    """A thought for each doing of the line, and for each thing told to be another."""
    from debilgi.language import by_places
    from debilgi.language.named_ties import named
    from debilgi.language.productive_nlg import (
        ClauseThought,
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
        SemanticTime,
    )

    if _OPEN.search(text):
        return ()
    line, ties = named(text)
    low, looks = line.low, line.looks
    hang: dict[int, list[int]] = defaultdict(list)
    for word, (to, _) in ties.items():
        hang[to].append(word)

    def called(word: int) -> str:
        return ties[word][1]

    def branch(word: int, but: frozenset[str] = frozenset({"conj", "acl:relcl", "parataxis"})):
        own, left = [word], [word]
        while left:
            more = [i for i in hang[left.pop()] if not (
                # («художник, который …», «Борис и пришёл»: a story that hangs on a thing)
                called(i) in but and looks[i].doing is not None and looks[i].part != "participle")]
            own += more
            left += more
        return sorted(own)

    def argument(word: int, place: str | None, leave: Iterable[int] = ()):
        small = next((i for i in hang[word] if called(i) == "case" and i < word), None)
        if small is None and looks[word].part == "number":
            small = next((i for i in hang[word] if looks[i].part == "preposition" and i < word), None)
        own = [i for i in branch(word) if i != small and i not in leave and looks[i].part != "mark"]
        if len(own) > _LONG:
            return None
        by, cases = low[small] if small is not None else None, looks[word].cases
        want = _CASE.get(place) if by is None else None
        case = want if want in cases else None if by else next((c for c in _BY if c in cases), None)
        read = _reads(low[word], lambda r: r.case == case) if case else None
        read = read or _reads(low[word], lambda r: True)
        lemma = read.lemma if read else low[word]
        if place is None:
            place = by_places._names().get(by) if by else _BY.get(case)
            if lemma in _TIME or by and any(_YEAR.fullmatch(low[i]) for i in own):
                place = "time"
            elif place in {"subject", "direct_object"}:
                place = "topic"

        def as_word(i):
            return ConceptLexeme(low[i], line.words[i])

        return SemanticDependency(place or "topic", ConceptArgument(
            ConceptLexeme(lemma, line.words[word], read.part_of_speech if read else "noun"),
            tuple(as_word(i) for i in own if i < word), by, case,
            tuple(as_word(i) for i in own if i > word)))

    def doer_of(word: int):
        """«Встал и пошёл»: who does the second is told with the first."""
        for _ in range(4):
            if called(word) != "conj" or ties[word][0] < 0:
                return None
            word = ties[word][0]
            if (who := next((i for i in hang[word] if called(i) == "nsubj"), None)) is not None:
                return argument(who, "subject")
        return None

    def beyond(word: int) -> int | None:
        """What hangs on the first thing from behind the dash that stands in no bracket."""
        deep = 0
        for at, sign in enumerate(line.words):
            deep += (sign == "(") - (sign == ")")
            if at > word and not deep and sign in {"—", "–", "-"}:
                return next((i for i in sorted(hang[word]) if i > at), None)
        return None

    def one_doer(word: int, told: list) -> list:
        """«Который объявлял протестантизм незаконным»: two were called who does it. One does; of the
        other, if its form allows, it is done to it."""
        doers = [d for d in told if d.role == "subject"]
        if len(doers) < 2 or any(d.role == "direct_object" for d in told):
            return told
        does = looks[word].doing

        def fits(d) -> int:
            named_ = looks[at[id(d)]].named
            goes = does is None or any(
                (not n or not does.number or n == does.number)
                and (n == "plural" or not g or not does.gender or g == does.gender)
                for n, g, _ in named_)
            return 2 * goes + ("accusative" not in looks[at[id(d)]].cases)

        who = max(doers, key=fits)
        return [d if d is who or d.role != "subject" or "accusative" not in looks[at[id(d)]].cases
                or does is None or does.takes != "tran" else
                SemanticDependency("direct_object", d.argument) for d in told]

    thoughts, at = [], {}
    for word in sorted(ties):
        doing, told, denied = looks[word].doing, [], False
        does = None
        if doing is not None and doing.kind in {"told", "state", "short"} and not any(
                called(i) == "cop" for i in hang[word] if doing.kind == "state"):
            does = _reads(low[word], lambda r: r.lemma == doing.lemma)
            predicate = ConceptLexeme(doing.lemma, line.words[word], "verb")
            tense = (does.tense if does else None) or "past"
            leave = ()
        elif (who := next((i for i in hang[word] if called(i) == "nsubj"), None)) is not None and (
                looks[word].doing is None):
            # «Площадь — 462 840 км²», «Иванов был химиком»: one thing is told to be another
            helper = next((i for i in hang[word] if called(i) == "cop"), None)
            predicate = ConceptLexeme("быть", line.words[helper] if helper is not None else "", "verb")
            tense = "past" if helper is not None and low[helper].startswith("был") else "present"
            leave = {i for one in hang[word] if one == who or called(one) in {"cop", "parataxis"}
                     for i in branch(one)}
            if (what := argument(word, "predicate_complement", leave)) is None:
                continue
            told.append(what)
        elif ties[word][0] < 0 and doing is None and (what := beyond(word)) is not None:
            # «Столица — Москва»: the ties took the first thing for the top; the dash parts the two
            predicate, tense = ConceptLexeme("быть", "", "verb"), "present"
            leave = branch(what)
            pair = argument(word, "subject", leave), argument(what, "predicate_complement")
            if None not in pair:
                thoughts.append(ClauseThought(
                    predicate, pair, confidence=0.45, semantic_time=SemanticTime(tense=tense),
                    evidence=("guess", "loose", FROM_TIES)))
            continue
        else:
            continue
        for one in sorted(hang[word]):
            if low[one] == "не":
                denied = True
            elif called(one) in _APART or leave and called(one) != "nsubj":
                continue
            elif (got := argument(one, _PLACE.get(called(one)))) is not None:
                told.append(got)
                at[id(got)] = one
        if not told:
            continue
        told = one_doer(word, told)
        if not any(d.role == "subject" for d in told):
            told.insert(0, doer_of(word) or SemanticDependency(
                "subject", by_places._no_one_named(does or _Someone)))
        thoughts.append(ClauseThought(
            predicate, tuple(told), negated=denied, confidence=0.45,
            semantic_time=SemanticTime(tense=tense), evidence=("guess", "loose", FROM_TIES)))
    return tuple(thoughts)


class _Someone:
    number, person = "singular", "third"


__all__ = ["FROM_TIES", "made"]
