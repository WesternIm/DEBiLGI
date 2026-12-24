"""What a thing is done for: «Тимур поехал в Омск, чтобы учиться.»

The doing is read as any other; what it is for stays with it as it was said, with only «мой» turned
to «твой». Only the bare form of a doing is taken («чтобы учиться»), since then it is the same one
who does both: «хочу, чтобы он пришёл» tells what is wished, not what for."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

FOR = "purpose"
_AFTER = re.compile(r"(?i)^(?P<doing>[^,.!?]+),\s*(?P<what>чтобы?\s[^,.!?]+)[.!]*\s*$")
_FIRST = re.compile(r"(?i)^(?P<what>чтобы?\s[^,.!?]+),\s*(?P<doing>[^,.!?]+)[.!]*\s*$")
_SO_MUCH = frozenset({"слишком", "чересчур", "достаточно", "недостаточно", "настолько"})
_ASKS = {"зачем": (FOR, "cause"), "почему": ("cause", FOR), "отчего": ("cause", FOR)}


def _turned(word: str) -> str:
    """«моей» → «твоей», as one who was told says it back."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY, deictic_counterpart

    for read in DEFAULT_MORPHOLOGY.parse_word(word.casefold()):
        if other := deictic_counterpart(read.lemma):
            form = {k: v for k, v in read.features().items() if k in {"case", "number", "gender"}}
            return DEFAULT_MORPHOLOGY.inflect(other, **form) or word
    return word


def as_told(piece: str) -> SemanticDependency | None:
    """«чтобы учиться» as a place of the doing it is said of."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = piece.split()
    reads = [DEFAULT_MORPHOLOGY.parse_word(w.casefold()) for w in words[1:]]
    if words[0].casefold() not in {"чтобы", "чтоб"} or not any(
            r and "INFN" in r[0].grammemes
            for r in reads) or any(not any(one.is_known for one in r) and w[:1] == w[:1].casefold()
                                   for r, w in zip(reads, words[1:], strict=True)):
        return None
    said = " ".join(["чтобы", *map(_turned, words[1:])])
    return SemanticDependency(FOR, ConceptArgument(ConceptLexeme(said, said, "clause")))


def read(line: str, whole: Callable[[str], tuple]) -> tuple[ClauseThought, ...]:
    """The doing of a line with what it is for, or nothing if the line tells no such thing."""
    if (found := _AFTER.match(line) or _FIRST.match(line)) is None or (
            place := as_told(found["what"])) is None:
        return ()
    doing = found["doing"].strip()
    told = whole(doing[:1].upper() + doing[1:] + ".")
    if len(told) != 1 or told[0].clause_kind != "statement" or (
            told[0].predicate_class != "lexical") or any(
            # («слишком устал, чтобы гулять» tells how much, and not what for)
            d.role == "unread" or d.argument.head.lemma in _SO_MUCH for d in told[0].dependencies):
        return ()
    return (replace(told[0], dependencies=(*told[0].dependencies, place)),)


def said(thought: ClauseThought, bare: Callable[[ClauseThought], tuple]) -> tuple | None:
    """The doing in words, and then what it is for."""
    what = next((d for d in thought.dependencies if d.role == FOR and (
        d.argument.head.part_of_speech == "clause")), None)
    if what is None:
        return None
    rest = replace(thought, dependencies=tuple(
        d for d in thought.dependencies if d is not what))
    return tuple(replace(s, text=f"{s.text.rstrip(' .!?…')}, {what.argument.head.surface}.")
                 for s in bare(rest))


def without(fact: ClauseThought) -> ClauseThought:
    kept = tuple(d for d in fact.dependencies if d.role != FOR)
    return fact if len(kept) == len(fact.dependencies) else replace(fact, dependencies=kept)


def asked(question: ClauseThought) -> tuple[ClauseThought, ...]:
    """«Зачем он поехал?» asks what it was for, and then why; «Почему?» the other way about."""
    word = next((d for d in question.dependencies if d.role == question.focus_role), None)
    if word is None:
        return ()
    if (word.argument.preposition, word.argument.head.lemma) == ("для", "что"):
        return (replace(question, focus_role=FOR, dependencies=tuple(  # «Для чего он уехал?»
            SemanticDependency(FOR, ConceptArgument(word.argument.head)) if d is word else d
            for d in question.dependencies)),)
    if question.focus_role != "cause":
        return ()
    return tuple(replace(question, focus_role=role, dependencies=tuple(
        replace(d, role=role) if d is word else d for d in question.dependencies))
        for role in _ASKS.get(word.argument.head.lemma, ()))
