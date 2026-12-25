"""The same thing told from the other side (``DEBILGI_THOUGHT_ASKING``).

«Мама подарила Оле куклу» and «Оля получила куклу от мамы» are one happening looked at by two of
those who are in it. A thought keeps the words it was told in, so what was told from one side was
not found when asked from the other. Here a fact is given its twin: the same ones in it, each in
the place the other word has for them.

Which words look at the same thing and whose place is where is seen in a lesson of pairs
(``DEBILGI_VIEWS_LESSON``) by who stands in both lines. A doing said of what it was done to
(«построен рабочими») is no other word but the same one: shown on a few doings, it holds for each.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

ENV_LESSON = "DEBILGI_VIEWS_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
ANY = "*"
_DOES, _DONE, _IS = "does", "done", "is"
_OF = "of"  # whose someone is: «жена Коли»
_FEW = 2
_READING: ContextVar[bool] = ContextVar("reading_the_views", default=False)


@dataclass(frozen=True)
class Place:
    role: str
    preposition: str | None = None
    case: str | None = None


@dataclass(frozen=True)
class Seen:
    """A happening as one word looks at it: the word and who is in which place of it."""

    side: tuple[str, str]  # (how, word)
    word: ConceptLexeme
    places: tuple[tuple[Place, ConceptArgument], ...]


@dataclass(frozen=True)
class Tie:
    one: tuple[str, str]
    other: tuple[str, str]
    word: ConceptLexeme                          # the word of the other side
    places: tuple[tuple[Place, Place], ...]      # place on this side → place on the other


# --- one thought as someone's view ---------------------------------------------------------------


def seen(thought: ClauseThought) -> Seen | None:
    if thought.predicate_class == "lexical":
        return Seen((_DOES, thought.predicate.lemma), thought.predicate, tuple(
            (Place(d.role, d.argument.preposition, d.argument.grammatical_case), d.argument)
            for d in thought.dependencies))
    parts = {d.role: d.argument for d in thought.dependencies}
    who, told = parts.get("subject"), parts.get("predicate_complement")
    if thought.predicate_class != "copular" or who is None or told is None or told.preposition:
        return None
    if thought.focus_role == "predicate_complement" and who.postmodifiers:
        who, told = told, who  # («Кто муж Ани?»)
    places = [(Place("subject", None, "nominative"), who)]
    if told.head.part_of_speech == "participle":
        if "unread" in parts:
            return None
        places += [(Place(role, a.preposition, a.grammatical_case), a)
                   for role, a in parts.items() if role not in {"subject", "predicate_complement"}]
        return Seen((_DONE, told.head.lemma), told.head, tuple(places))
    if len(told.postmodifiers) == 1 and told.postmodifiers[0].part_of_speech in {
            "noun", "pronoun"}:
        places.append((Place(_OF, None, "genitive"), ConceptArgument(
            told.postmodifiers[0], grammatical_case="genitive")))
    elif told.postmodifiers:
        return None
    places += [(Place(role, a.preposition, a.grammatical_case), a) for role, a in parts.items()
               if role not in {"subject", "predicate_complement"}]
    return Seen((_IS, told.head.lemma), told.head, tuple(places))


# --- the lesson ----------------------------------------------------------------------------------


def ties() -> tuple[Tie, ...]:
    path = lesson_path()
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return ()


def opposite(quality: str) -> str | None:
    """«высокий» → «низкий»: the quality that was shown to say the same from the other end."""
    if _READING.get():
        return None  # (the lesson itself is being read)
    ends = {("subject", "comparison"), ("comparison", "subject")}
    return next((tie.other[1] for tie in ties() if tie.one == (_IS, quality)
                 and tie.other[0] == _IS and {(a.role, b.role) for a, b in tie.places} == ends),
                None)


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "views.txt"


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> tuple[Tie, ...]:
    from debilgi.language.semantic_graph import read_thoughts

    reading = _READING.set(True)
    try:
        return _shown(path, read_thoughts)
    finally:
        _READING.reset(reading)


def _shown(path: Path, read_thoughts) -> tuple[Tie, ...]:
    found: list[Tie] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") != 1:
            continue
        sides = [read_thoughts(part.strip(), perspective="other") for part in line.split("|")]
        if any(len(side) != 1 for side in sides):
            continue
        one, other = (seen(side[0]) for side in sides)
        if one is None or other is None:
            continue
        for a, b in ((one, other), (other, one)):
            if (tie := _tie(a, b)) is not None:
                found.append(tie)
    return (*found, *_for_each_doing(found))


def _tie(one: Seen, other: Seen) -> Tie | None:
    where = {argument.head.lemma: place for place, argument in other.places}
    places = tuple((place, where[argument.head.lemma]) for place, argument in one.places
                   if argument.head.lemma in where)
    if len(places) != len(other.places) or len(places) < 2:
        return None  # (someone in it is told by one side only)
    return Tie(one.side, other.side, other.word, places)


def _for_each_doing(found: Iterable[Tie]) -> tuple[Tie, ...]:
    """One word looked at from both ends: what was shown of a few doings holds for each."""
    shown: dict[tuple, set[str]] = {}
    for tie in found:
        if tie.one[1] == tie.other[1]:
            shown.setdefault((tie.one[0], tie.other[0], tie.places), set()).add(tie.one[1])
    return tuple(Tie((one, ANY), (other, ANY), ConceptLexeme(ANY, ANY, "verb"), places)
                 for (one, other, places), words in shown.items() if len(words) >= _FEW)


# --- the twins of facts --------------------------------------------------------------------------


def twins(question: ClauseThought,
          facts: Iterable[ClauseThought]) -> list[tuple[int, ClauseThought]]:
    """Each fact that looks at what is asked from the other side, turned round: (its place among
    the facts, the twin)."""
    asked = seen(question)
    if asked is None:
        return []
    facts = tuple(facts)
    # («Что подарили Оле?»: whoever did it is not asked)
    anyone = next((d for d in question.dependencies if d.role == "subject"
                   and d.argument.head.lemma == "кто-то"), None)
    if anyone is not None:
        return [(at, replace(fact, dependencies=tuple(
            anyone if d.role == "subject" else d for d in fact.dependencies),
            predicate=replace(fact.predicate, features=question.predicate.features)))
            for at, fact in enumerate(facts) if fact.clause_kind == "statement"
            and fact.predicate.lemma == question.predicate.lemma]
    near = [tie for tie in ties() if tie.other in {asked.side, (asked.side[0], ANY)}]
    turned = []
    for at, fact in enumerate(facts) if near else ():
        if fact.clause_kind != "statement" or (told := seen(fact)) is None:
            continue
        for tie in near:
            if tie.one == told.side or tie.one == (told.side[0], ANY) and (
                    told.side[1] == asked.side[1]):
                if (twin := _turned(fact, told, tie, asked)) is not None:
                    turned.append((at, twin))
                break
    return turned


def _turned(fact: ClauseThought, told: Seen, tie: Tie, asked: Seen) -> ClauseThought | None:
    to = {(p.role, p.preposition): there for p, there in tie.places}
    places = []
    for place, argument in told.places:
        there = to.get((place.role, place.preposition))
        if there is None:
            if place.role in {"time", "location"}:
                places.append((place, argument))  # (where and when it was is the same)
                continue
            return None
        places.append((there, replace(argument, preposition=there.preposition,
                                      grammatical_case=there.case)))
    who = next((a for p, a in places if p.role == "subject"), None)
    if who is None:
        return None
    how = tie.other[0]
    word = tie.word if tie.word.lemma != ANY else ConceptLexeme(
        told.word.lemma, told.word.lemma, "participle" if how == _DONE else "verb")
    if how == _DOES:
        return replace(fact, predicate=_agreeing(word, fact, told, who), predicate_class="lexical",
                       dependencies=tuple(SemanticDependency(p.role, a) for p, a in places),
                       focus_role=None, evidence=())
    of = next((a for p, a in places if p.role == _OF), None)
    complement = ConceptArgument(
        word if how == _IS else _done(word, who), grammatical_case="nominative",
        postmodifiers=(_in_genitive(of.head),) if of is not None else ())
    rest = [SemanticDependency(p.role, a) for p, a in places
            if p.role not in {"subject", _OF}]
    return replace(fact, predicate=ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
                   predicate_class="copular", focus_role=None, evidence=(), dependencies=(
                       SemanticDependency("subject", who),
                       SemanticDependency("predicate_complement", complement), *rest))


def _in_genitive(word: ConceptLexeme) -> ConceptLexeme:
    number = dict(word.features).get("number", "singular")
    form = DEFAULT_MORPHOLOGY.inflect(word.lemma, case="genitive", number=number)
    return replace(word, surface=form or word.surface)


def _agreeing(word: ConceptLexeme, fact: ClauseThought, told: Seen,
              who: ConceptArgument) -> ConceptLexeme:
    """The doing in the time it was told in, said of whoever does it on this side."""
    was = dict(fact.predicate.features) if told.side[0] == _DOES else {
        "aspect": "perfective", "mood": "indicative", "tense": "past"}
    own = dict(who.head.features)
    features = {k: v for k, v in (dict(word.features) | {
        k: was[k] for k in ("mood", "tense", "aspect") if k in was}).items()
        if k not in {"gender", "number", "person"}}
    features["number"] = own.get("number", "singular")
    if features.get("tense") == "past":
        if features["number"] == "singular":
            features["gender"] = own.get("gender", "masculine")
    else:
        features["person"] = "third"
    return ConceptLexeme(word.lemma, word.lemma, "verb", tuple(sorted(features.items())))


def _done(word: ConceptLexeme, who: ConceptArgument) -> ConceptLexeme:
    own = dict(who.head.features)
    return ConceptLexeme(word.lemma, word.surface, "participle", tuple(sorted({
        "number": own.get("number", "singular"),
        **({"gender": own["gender"]} if "gender" in own else {})}.items())))
