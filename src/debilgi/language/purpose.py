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


def fetched(thoughts: tuple[ClauseThought, ...]) -> tuple[ClauseThought, ...]:
    """«Антон пошёл в магазин за хлебом»: of one who goes somewhere, what stands with «за» is not
    where he is but what he goes for («сидит за столом» goes nowhere)."""
    return tuple(_fetches(t) if t.predicate_class == "lexical" else t for t in thoughts)


def _fetches(thought: ClauseThought) -> ClauseThought:
    behind = [d for d in thought.dependencies if d.role in {"location", "topic"}
              and d.argument.preposition == "за" and _case(d.argument) == "instrumental"]
    if len(behind) != 1 or any(d.role == FOR for d in thought.dependencies):
        return thought
    to = any(d.role == "location" and d.argument.preposition in {"в", "на"} and _case(
        d.argument) == "accusative" for d in thought.dependencies)
    living = dict(behind[0].argument.head.features).get("animacy") == "animate"
    if not to and (living or not _goes(thought)):  # («пошёл за Олей»: after her)
        return thought
    return replace(thought, focus_role=FOR if thought.focus_role == behind[0].role and (
        behind[0].argument.head.lemma in {"что", "кто"}) else thought.focus_role,
        dependencies=tuple(replace(d, role=FOR) if d is behind[0] else d
                           for d in thought.dependencies))


def _case(argument: ConceptArgument) -> str | None:
    return argument.grammatical_case or dict(argument.head.features).get("case")


def _goes(thought: ClauseThought) -> bool:
    """Whether the lesson of told cases has this very doing take one somewhere."""
    from debilgi.language.aftermath import lesson

    known = lesson()
    place = ConceptArgument(ConceptLexeme("сад", "сад", "noun", (
        ("animacy", "inanimate"), ("case", "accusative"), ("number", "singular"))),
        preposition="в", grammatical_case="accusative")
    doing = replace(thought, clause_kind="statement", focus_role=None, dependencies=(
        *(d for d in thought.dependencies if d.role in {"subject", "direct_object"}),
        SemanticDependency("location", place)))
    follows = known.after(doing) if known is not None else None
    return follows is not None and not follows[1] and follows[0] is not None and any(
        p.role == "location" for p in follows[0].places)


def said(thought: ClauseThought, bare: Callable[[ClauseThought], tuple]) -> tuple | None:
    """The doing in words, and then what it is for."""
    from debilgi.language.productive_nlg import realize_argument

    what = next((d for d in thought.dependencies if d.role == FOR), None)
    if what is None:
        return None
    if thing := what.argument.head.part_of_speech != "clause":
        words = realize_argument(what.argument, predicate_lemma=thought.predicate.lemma,
                                 role="topic")
        if thought.clause_kind == "question" or not words:
            return None
    rest = replace(thought, dependencies=tuple(
        d for d in thought.dependencies if d is not what))
    end = f" {words}." if thing else f", {what.argument.head.surface}."
    return tuple(replace(s, text=s.text.rstrip(" .!?…") + end)
                 for s in bare(rest))


def without(fact: ClauseThought) -> ClauseThought:
    kept = tuple(d for d in fact.dependencies if d.role != FOR)
    return fact if len(kept) == len(fact.dependencies) else replace(fact, dependencies=kept)


def asked(question: ClauseThought) -> tuple[ClauseThought, ...]:
    """«Зачем он поехал?» asks what it was for, and then why; «Почему?» the other way about."""
    word = next((d for d in question.dependencies if d.role == question.focus_role), None)
    if word is None:
        return ()
    if question.focus_role == FOR:  # («За чем он пошёл?»)
        return (question,)
    if (word.argument.preposition, word.argument.head.lemma) == ("для", "что"):
        return (replace(question, focus_role=FOR, dependencies=tuple(  # «Для чего он уехал?»
            SemanticDependency(FOR, ConceptArgument(word.argument.head)) if d is word else d
            for d in question.dependencies)),)
    if question.focus_role != "cause":
        return ()
    return tuple(replace(question, focus_role=role, dependencies=tuple(
        replace(d, role=role) if d is word else d for d in question.dependencies))
        for role in _ASKS.get(word.argument.head.lemma, ()))
