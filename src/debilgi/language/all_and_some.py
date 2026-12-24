"""«Все», «некоторые», «ни один», «только», «не все»: thought of as what may be there at all
(``DEBILGI_THOUGHT_ASKING``).

Whoever hears «Все коты звери» knows there is no cat that is no beast; «Некоторые коты спят», that
there is a cat asleep. So nothing here is a scheme of inference. Every sort of thing there might be
(a cat, a beast, not asleep) is laid out; what was told of all, or of none, takes sorts away; what
was told of some, or of one by name, says that one of a few sorts is there. What is asked is so when
it is so of everything that is left, is not so when it cannot be, and is not known otherwise. Any
number of told things work together, in whatever order they were told.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

RULE = "rule:all_and_some"
_SORTS = 9  # (so many things told of at once: 512 sorts of what there may be)
_ALL = frozenset({"весь", "каждый", "любой", "всякий"})
_SOME = frozenset({"некоторый", "многие", "несколько", "какой-то", "отдельный", "иной"})
_NONE, _ONLY = "никакой", "только"


@dataclass(frozen=True)
class _Claim:
    """«all»: no sort with ``has`` and without ``is_``; «none»: none with both; «some», «some_not»:
    one is there with ``has`` and with, or without, ``is_``; «one»: the one so named is ``is_``."""

    how: str
    has: frozenset
    is_: tuple
    holds: bool = True          # (for «one»: whether it is told to be so)
    who: str = ""
    fact: ClauseThought | None = None
    sure: bool = True

    def negates(self) -> bool:
        return not self.holds


def _role(thought: ClauseThought, role: str) -> ConceptArgument | None:
    return next((d.argument for d in thought.dependencies if d.role == role), None)


def _kind(lemma: str) -> tuple:
    return "is", lemma


def _what(thought: ClauseThought) -> tuple | None:
    """What is told of the thing, by itself: «любят рыбу» of cats and of Рекс is the same."""
    rest = [d for d in thought.dependencies if d.role != "subject"]
    if any(d.role in {"unread", "condition", "cause", "time"} for d in rest):
        return None
    if thought.predicate_class == "copular" and len(rest) == 1 and (
            rest[0].role == "predicate_complement") and not rest[0].argument.preposition and not (
                rest[0].argument.modifiers or rest[0].argument.postmodifiers):
        return _kind(rest[0].argument.head.lemma)
    when = thought.semantic_time.tense if thought.semantic_time.tense in {"past", "future"} else ""
    return "does", thought.predicate.lemma, when, frozenset(
        (d.role, d.argument.preposition or "", d.argument.head.lemma,
         tuple(sorted(m.lemma for m in d.argument.modifiers))) for d in rest)


def _claim(thought: ClauseThought) -> _Claim | None:
    thing, what = _role(thought, "subject"), _what(thought)
    if thing is None or what is None or thing.preposition or thing.postmodifiers or (
            thing.head.part_of_speech not in {"noun", "adjective"}):
        return None
    said = [m.lemma for m in thing.modifiers]
    how = next((h for h, words in (("all", _ALL), ("some", _SOME), ("none", {_NONE}),
                                   ("only", {_ONLY})) if set(said) & words), None)
    qualities = [m for m in thing.modifiers if m.lemma not in _ALL | _SOME | {_NONE, _ONLY}]
    if any(m.part_of_speech not in {"adjective", "participle"} for m in qualities):
        return None
    has = frozenset({_kind(thing.head.lemma), *(_kind(m.lemma) for m in qualities)})
    sure, no = "guess" not in thought.evidence, thought.negated
    many = dict(thing.head.features).get("number") == "plural"
    if how is None:
        if qualities:
            return None
        if many:  # («Коты звери»: said of them at large; «Собаки съели котлету» is of a few)
            if what[0] == "does" and what[2]:
                return None
            return _Claim("none" if no else "all", has, what, fact=thought, sure=False)
        return _Claim("one", has, what, not no, thing.head.lemma, thought, sure)
    if how == "none":
        return _Claim("none", has, what, fact=thought, sure=sure) if no else None
    if how == "only":
        # («Только студенты спят»: whoever sleeps is a student)
        return None if no or len(has) > 1 else _Claim(
            "all", frozenset({what}), next(iter(has)), fact=thought, sure=sure)
    if how == "all":
        return _Claim("none" if no else "all", has, what, fact=thought, sure=sure)
    return _Claim("some_not" if no else "some", has, what, fact=thought, sure=sure)


def _near(asked: _Claim, claims: list[_Claim]) -> list[_Claim]:
    """The claims that hang together with what is asked, the nearest first."""
    known, taken = {*asked.has, asked.is_}, []
    if asked.how == "one":
        known |= {("who", asked.who)}
    while more := [c for c in claims if c not in taken and known & {
            *c.has, c.is_, *([("who", c.who)] if c.how == "one" else [])}]:
        for claim in more:
            things = {t for c in (*taken, claim) for t in (*c.has, c.is_)} | {
                *asked.has, asked.is_}
            if len(things) > _SORTS + len({c.who for c in (*taken, claim) if c.how == "one"}):
                return taken
            taken.append(claim)
            known |= {*claim.has, claim.is_}
    return taken


def _judge(asked: _Claim, claims: list[_Claim]) -> bool | None:
    """True, False, or None where it is not known (or where the told goes against itself)."""
    names = {c.who for c in (*claims, asked) if c.how == "one"}
    things = sorted({t for c in (*claims, asked) for t in (
        *(() if c.how == "one" else c.has), c.is_)}, key=repr)
    if len(things) > _SORTS:
        return None
    at = {thing: i for i, thing in enumerate(things)}

    def is_(sort, thing) -> bool:
        return sort[at[thing]]

    def has(sort, claim) -> bool:
        return all(is_(sort, thing) for thing in claim.has)

    left = [sort for sort in itertools.product((False, True), repeat=len(things)) if not any(
        c.how in {"all", "none"} and has(sort, c) and is_(sort, c.is_) == (c.how == "none")
        for c in claims)]
    there = [[s for s in left if has(s, c) and is_(s, c.is_) == (c.how == "some")]
             for c in claims if c.how in {"some", "some_not"}]
    # (whoever speaks of cats means that there are cats)
    there += [[s for s in left if is_(s, thing)] for thing in things if thing[0] == "is"]
    there += [[s for s in left if has(s, c)] for c in (*claims, asked) if c.how != "one"]
    ones = {who: [s for s in left if all(is_(s, c.is_) == c.holds for c in claims
                                         if c.how == "one" and c.who == who)] for who in names}
    there += ones.values()
    if not all(there):
        return None
    if asked.how == "one":
        so = {is_(s, asked.is_) for s in ones[asked.who]}
        return so.pop() if len(so) == 1 else None

    def goes(sort) -> bool:  # (a sort of the kind asked about that shows it is so of some)
        return has(sort, asked) and is_(sort, asked.is_) == (asked.how in {"some", "none"})

    # «some»: one of these is there; «all» and «none» fail by one of these
    shown, possible = any(all(map(goes, w)) for w in there), any(map(goes, left))
    if asked.how in {"some", "some_not"}:
        return True if shown else None if possible else False
    return False if shown else None if possible else True


def decided(question: ClauseThought, told: tuple[ClauseThought, ...],
            ones: bool = False) -> tuple[ClauseThought, tuple[ClauseThought, ...]] | None:
    """(what is so, the records it rests on), of a question about all, some or none; with ``ones``
    of one by name too. None where nothing told settles it."""
    if question.clause_kind != "question" or question.focus_role is not None or (
            asked := _claim(question)) is None or (asked.how == "one") != ones or (
                not ones and not asked.sure):
        return None
    claims = [c for f in told if f.clause_kind == "statement" and "deontic" not in f.evidence
              and (c := _claim(f)) is not None]
    from debilgi.language.nuances import other_senses

    of_two = {k for c in (*claims, asked) for k in (*c.has, c.is_) if k[0] == "is"
              and any(other_senses(k[1], told))}  # («Наша команда зовёт себя рыбами»)
    claims = [c for c in claims if c.how != "one" or c.is_ not in of_two]
    for sure in (True, False):
        among = _near(asked, [c for c in claims if c.sure or not sure])
        so = _judge(asked, among)
        if so is None:
            continue
        for claim in list(among):  # (only what it rests on)
            if len(among) > 1 and _judge(asked, rest := [c for c in among if c is not claim]
                                         ) == so:
                among = rest
        if not so and asked.how == "all" and all(c.how == "one" for c in among):
            return None  # («Мурка не любит рыбу»: who it is says more than that there are some)
        said = _said(question, asked, so)
        if not sure:
            said = replace(said, evidence=(*said.evidence, "guess"))
        return said, tuple(c.fact for c in among)
    return None


def asked_of(question: ClauseThought) -> bool:
    """Whether it asks if something is so of all, some or none: that another thing is told of them
    answers nothing then."""
    return question.focus_role is None and (asked := _claim(question)) is not None and (
        asked.how != "one" and asked.sure)


def _quality(thought: ClauseThought) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    said = _role(thought, "predicate_complement")
    return said is not None and any(r.part_of_speech in {"adjective", "participle"} for r in (
        DEFAULT_MORPHOLOGY.parse_word(said.head.surface.casefold())[:3]))


def leaves_open(question: ClauseThought, instead: ClauseThought, told) -> bool:
    """«Боб слон?», told that he is a beast and that all elephants are: he may be one. (Told that
    he is a parrot, and nothing of parrots and crows, he is no crow.)"""
    asked, other = _claim(question), _claim(instead)
    if asked is None or other is None or {asked.how, other.how} != {"one"} or other.negates() or (
            asked.is_[0] != "is"):
        return False
    if len({_quality(t) for t in (question, instead)}) == 2:
        return True  # («Боб рыжий?», told that he is a cat: a cat may be ginger, and not)
    under, more = {asked.is_}, True
    claims = [c for f in told if f.clause_kind == "statement" and (c := _claim(f)) is not None]
    while more:
        more = {c.is_ for c in claims if c.how == "all" and c.has <= under} - under
        under |= more
    return other.is_ in under or any(c.how == "some" and {*c.has, c.is_} == {asked.is_, other.is_}
                                     for c in claims)


def _said(question: ClauseThought, asked: _Claim, so: bool) -> ClauseThought:
    """What is so, said as people say it: «Все коты звери?» when not so is «Некоторые коты не
    звери»."""
    told = replace(question, clause_kind="statement", response_polarity=None, evidence=())
    if asked.how == "one":
        return replace(told, negated=so == question.negated if not question.negated else so)
    if so:
        return told
    how = {"all": "some_not", "some_not": "all", "some": "none", "none": "some"}[asked.how]
    if any(m.lemma == _ONLY for m in _role(question, "subject").modifiers):
        return replace(told, negated=True)
    return _told_of(told, how)


def _told_of(thought: ClauseThought, how: str) -> ClauseThought:
    """The same thing said of all, of some or of none."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    number = "singular" if how == "none" else "plural"
    lemma, form = {"all": ("весь", "все"), "none": (_NONE, "ни один")}.get(
        how, ("некоторый", "некоторые"))

    def put(d: SemanticDependency) -> SemanticDependency:
        head = d.argument.head
        if d.role not in {"subject", "predicate_complement"} or dict(head.features).get(
                "number") in {None, number}:
            changed = head
        else:
            case = dict(head.features).get("case") or "nominative"
            changed = replace(head, surface=DEFAULT_MORPHOLOGY.inflect(
                head.lemma, case=case, number=number) or head.surface, features=tuple(
                    (k, number if k == "number" else v) for k, v in head.features))
        kept = tuple(m for m in d.argument.modifiers
                     if m.lemma not in _ALL | _SOME | {_NONE, _ONLY})
        return replace(d, argument=replace(d.argument, head=changed, modifiers=(
            ConceptLexeme(lemma, form, "adjective", (("case", "nominative"), ("number", number))),
            *kept) if d.role == "subject" else d.argument.modifiers))

    return replace(thought, negated=how in {"some_not", "none"},
                   dependencies=tuple(map(put, thought.dependencies)))


_NOT_ALL = re.compile(r"^\s*(?:неправда|неверно)\s*,?\s*что\s+все\s+|^\s*не\s+все\s+", re.I)


def as_told(text: str) -> str:
    """«Не все птицы летают», «Неправда, что все птицы летают»: some do not."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if (said := _NOT_ALL.match(text)) is None:
        return text
    words = text[said.end():].split()
    at = next((i for i, w in enumerate(words) if (r := DEFAULT_MORPHOLOGY.parse_word(
        w.strip(".,!?").casefold())) and r[0].part_of_speech == "verb"), 1)
    return " ".join(("Некоторые", *words[:at], "не", *words[at:])) if len(words) > at else text


__all__ = ["RULE", "as_told", "asked_of", "decided", "leaves_open"]
