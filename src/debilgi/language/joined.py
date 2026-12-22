"""Several things in one place of a thought (``DEBILGI_THOUGHT_PARTS``): «Бабушка и дед продали
дачу».

A record holds one thing in each place, and what is told of two is a record of each, marked as told
together. Here they come together again: answers that differ only in the asked place are one answer
(«Бабушка и дед продали дачу.»), and a question put about several is asked of each. The others in a
place are kept beside the first, in a role of their own (``beside:subject``), so a thought without
them is as it always was.
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

BESIDE = "beside:"
TOLD_TOGETHER = "told_together:"
TOLD_AS = "told_as:"  # which of them it was, so that they are said in the order they were told in
_MOST = 8
_THEY = ConceptLexeme("они", "они", "pronoun", (
    ("case", "nominative"), ("number", "plural"), ("person", "third")))


def beside(thought: ClauseThought) -> tuple[SemanticDependency, ...]:
    return tuple(d for d in thought.dependencies if d.role.startswith(BESIDE))


def _key(argument: ConceptArgument) -> tuple:
    return (argument.head.lemma, argument.preposition, tuple(m.lemma for m in argument.modifiers),
            tuple(m.lemma for m in argument.postmodifiers))


def together(thoughts, role: str | None) -> ClauseThought | None:
    """One thought of several that say the same but for what stands in ``role``."""
    from debilgi.language.semantic_graph import proposition_key

    first, *more = thoughts
    if role is None or len(thoughts) > _MOST or first.predicate_class != "lexical" and not (
            first.predicate.lemma == "быть" and any(d.role == "location" or d.role == "topic"
                                                    for d in first.dependencies)):
        return None

    def rest(thought):
        return proposition_key(replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d.role != role)))

    def held(thought):
        return [d.argument for d in thought.dependencies if d.role == role]

    if any(rest(t) != rest(first) or len(held(t)) != 1 or beside(t) for t in thoughts):
        return None
    others, seen = [], {_key(held(first)[0])}
    if any(a.head.lemma in {"я", "ты", "мы", "вы"} for t in thoughts for a in held(t)):
        return None
    for thought in more:
        argument = held(thought)[0]
        if argument.preposition != held(first)[0].preposition:
            return None
        if _key(argument) not in seen:
            seen.add(_key(argument))
            others.append(SemanticDependency(BESIDE + role, argument))
    return replace(first, dependencies=(*first.dependencies, *others),
                   confidence=min(t.confidence for t in thoughts),
                   evidence=tuple(dict.fromkeys(e for t in thoughts for e in t.evidence)))


def apart(thought: ClauseThought) -> tuple[ClauseThought, ...]:
    """A thought about several as a thought about each."""
    more = beside(thought)
    if not more:
        return (thought,)
    role = more[0].role[len(BESIDE):]
    bare = replace(thought, dependencies=tuple(
        d for d in thought.dependencies if d not in more))
    return (bare, *(replace(bare, dependencies=tuple(
        replace(d, argument=m.argument) if d.role == role else d for d in bare.dependencies))
        for m in more))


def listed(words) -> str:
    *first, last = words
    return f"{', '.join(first)} и {last}" if first else last


def said_together(thought: ClauseThought, realize, realize_argument):
    """The surfaces of a thought about several: those who do are said where «they» would stand,
    and any other things where the first of them stands."""
    more = beside(thought)
    role = more[0].role[len(BESIDE):]
    bare = apart(thought)[0]
    place = next(d for d in bare.dependencies if d.role == role)
    every = [realize_argument(a, predicate_lemma=thought.predicate.lemma, role=role) or ""
             for a in (place.argument, *(d.argument for d in more))]
    if not all(every):
        return ()
    said, instead = listed(every), every[0]
    if role == "subject":
        features = tuple((k, "plural" if k == "number" else v)
                         for k, v in bare.predicate.features if k != "gender")
        bare = replace(
            bare, predicate=replace(bare.predicate, features=features), dependencies=tuple(
                replace(d, argument=ConceptArgument(_THEY)) if d is place else d
                for d in bare.dependencies))
        instead = _THEY.surface
    found = []
    for surface in realize(bare):
        text, times = re.subn(rf"(?i)(?<!\w){re.escape(instead)}(?!\w)", lambda _: said,
                              surface.text, count=1)
        if times:
            found.append(replace(surface, text=text[:1].upper() + text[1:]))
    return tuple(found)


def all_told(question: ClauseThought, moves, facts):
    """The answers a question has on the records, said as one. Records told together answer
    together, whatever is known of the place; answers that shut each other out stay apart."""
    from debilgi.language.semantic_graph import _answered_by, _filled, proposition_key

    kinds = [kind for kind, _ in moves]
    if question.focus_role is None or not kinds or kinds[0] not in {"answer", "conflict"}:
        return moves
    answers = [t for kind, t in moves if kind == kinds[0]]
    rest_on = {e for t in answers for e in t.evidence if e.startswith("answer_on:")}
    used = [f for f in facts if f"answer_on:{proposition_key(f)!r}" in rest_on]
    marks = {e for f in used for e in f.evidence if e.startswith(TOLD_TOGETHER)}
    if marks:
        mates = [f for f in facts if marks & set(f.evidence) and f not in used
                 and _answered_by(question, f) is not None]
        answers += [replace(_filled(question, f), confidence=answers[0].confidence, evidence=(
            f"answer_on:{proposition_key(f)!r}",)) for f in mates]
    if len(marks) == 1:
        order = {f"answer_on:{proposition_key(f)!r}": int(e[len(TOLD_AS):]) for f in facts
                 if marks & set(f.evidence) for e in f.evidence if e.startswith(TOLD_AS)}
        answers.sort(key=lambda t: min((order[e] for e in t.evidence if e in order), default=0))
    if len(answers) < 2 or kinds[0] == "conflict" and not (
            len(marks) == 1 and all(marks & set(f.evidence) for f in used)):
        return moves
    one = together(answers, question.focus_role)
    if one is None:
        return moves
    one = replace(one, evidence=tuple(e for e in one.evidence if e != "conflict"))
    return (("answer", one), *(m for m in moves if m[0] != kinds[0]))


def asked_of_each(question: ClauseThought, answer):
    """A question about several: what the records say of each, together where it is the same. Where
    they say nothing of one, only the others are spoken of."""
    from debilgi.language.semantic_graph import proposition_key

    role = beside(question)[0].role[len(BESIDE):]
    told, steps = {}, []
    for part in apart(question):
        moves = answer(part)
        steps += [m for m in moves if m[0] == "step"]
        if moves and moves[0][0] == "answer":
            said = moves[0][1]
            key = proposition_key(replace(said, dependencies=tuple(
                d for d in said.dependencies if d.role != role)))
            told.setdefault(key, []).append(said)
    if not told:
        return (("unknown", replace(question, evidence=(
            *question.evidence, "unknown:records"))),)
    found = []
    for same in told.values():
        one = together(same, role) if len(same) > 1 else same[0]
        found += [("answer", t) for t in ((one,) if one is not None else same)]
    return (*found, *dict.fromkeys(steps))
