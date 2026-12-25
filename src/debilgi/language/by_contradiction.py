"""«Если Захар спит, то лампа не горит. Лампа горит. Захар спит?» (``DEBILGI_THOUGHT_ASKING``).

What is asked is supposed to be so, and what follows from it is held against what was told: where
the two cannot both be, it is not so; and the same with its not being so. No scheme of reasoning is
written down here: whatever the records are answered by (kinds, conditions, orders) is asked again
with the supposed thing among them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import replace

from debilgi.language import thinking
from debilgi.language.productive_nlg import ClauseThought

_SUPPOSING: ContextVar[bool] = ContextVar("supposing_the_opposite", default=False)


def follows(question: ClauseThought, told: tuple[ClauseThought, ...],
            moves: Callable) -> ClauseThought | None:
    """What must be so of the question, for its opposite would go against something told."""
    if _SUPPOSING.get() or question.clause_kind != "question" or (
            question.focus_role is not None):
        return None
    against = list(_may_be_against(question, told))  # (the later told first)
    if not against:
        return None
    token = _SUPPOSING.set(True)
    try:
        for negated in (False, True):
            supposed = replace(question, clause_kind="statement", negated=negated, evidence=(),
                               confidence=1.0)
            for fact in against:
                if not thinking.goes_on():
                    return None
                if (used := _cannot_both_be(supposed, fact, told, moves)) is not None:
                    from debilgi.language.applied import APPLIED

                    return replace(supposed, negated=not negated, confidence=0.8, evidence=tuple(
                        dict.fromkeys((f"rule:{APPLIED}", *used))))
    finally:
        _SUPPOSING.reset(token)
    return None


def _cannot_both_be(supposed: ClauseThought, fact: ClauseThought, told, moves
                    ) -> tuple[str, ...] | None:
    """The records by which the opposite of ``fact`` follows from what is supposed."""
    from debilgi.language.semantic_graph import proposition_key

    asked = replace(fact, clause_kind="question", focus_role=None, negated=False, evidence=())
    own = f"answer_on:{proposition_key(supposed)!r}"
    for kind, answer in moves(asked, (*(t for t in told if t is not fact), supposed)):
        if kind != "answer" or answer.negated == fact.negated or own not in answer.evidence or {
                "guess", "correction", "latest_told"} & set(answer.evidence):
            continue
        return (f"answer_on:{proposition_key(fact)!r}", *(
            e for e in answer.evidence if e.startswith("answer_on:") and e != own))
    return None


def _may_be_against(question: ClauseThought, told) -> Iterator[ClauseThought]:
    """Told of single things, where what is told of a kind or under a condition that hangs on
    what is asked could say otherwise."""
    from debilgi.language.applied import _of_kind, _parts_of, _role
    from debilgi.language.semantic_graph import conditional

    of = _role(question, "predicate_complement")
    follow = set()
    for thought in told:
        if conditional(thought):
            parts = _parts_of(_role(thought, "condition").head.surface)
            if any(p.predicate.lemma == question.predicate.lemma for p in parts):
                follow.add(thought.predicate.lemma)
        elif thought.clause_kind == "statement" and of is not None and (
                kind := _of_kind(thought)) is not None and kind == (of.head.lemma, True):
            follow.add(thought.predicate.lemma)
    for fact in reversed(told):
        if follow and fact.clause_kind == "statement" and fact.predicate.lemma in follow and (
                not conditional(fact) and "guess" not in fact.evidence
                and _of_kind(fact) is None):
            yield fact


__all__ = ["follows"]
