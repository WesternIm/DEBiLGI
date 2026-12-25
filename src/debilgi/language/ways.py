"""All the ways things may be, given what was told under conditions (``DEBILGI_THOUGHT_ASKING``).

«Если Захар поёт, Марат спит. Если Захар не поёт, Марат спит.»: whichever it is, he sleeps. «Если
Глеб не спит, то Глеб спит»: then he does. «Глеб бреет всех, кто не бреет себя, и только их»: he
can neither shave himself nor not. No scheme of reasoning is written down here. What the
conditions speak of either is so or is not. Something is so where there is no way for it not to be
that goes with all that was told; where there is no way at all, what was told cannot all be. A way
is looked for by putting what must be first, and only then trying one thing both ways.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from debilgi.language import thinking
from debilgi.language.productive_nlg import ClauseThought


@dataclass(frozen=True)
class Settled:
    so: bool | None  # ``None``: neither can be
    used: tuple[ClauseThought, ...]


def _spoken_of(thought: ClauseThought) -> tuple:
    """What a thought is about, whether it is so or not: «Глеб бреет Глеба» is «бреет себя»."""
    from debilgi.language.semantic_graph import CONDITION_ROLE, proposition_key

    by = next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"), None)
    said = []
    for d in thought.dependencies:
        if d.role == CONDITION_ROLE:
            continue
        head, whose = d.argument.head, d.argument.head.lemma.casefold()
        if d.role != "subject" and whose == "себя" and by:
            whose = by
        said.append((d.role, whose, d.argument.preposition, tuple(
            m.lemma for m in d.argument.modifiers), tuple(
                getattr(p, "lemma", str(p)) for p in d.argument.postmodifiers),
            head.participant_ref))
    return proposition_key(thought)[:3], tuple(sorted(said, key=repr))


def settled(question: ClauseThought, told: tuple[ClauseThought, ...],
            moves: Callable[[ClauseThought, tuple], tuple]) -> Settled | None:
    """Whether what is asked is so in every way that is left, and by what was told."""
    from debilgi.language.applied import _parts_of, _role
    from debilgi.language.semantic_graph import CONDITION_ROLE, conditional

    if question.clause_kind != "question" or question.focus_role is not None:
        return None
    rules = []  # (what it takes, what follows, the record)
    thoughts: dict = {}
    for fact in told:
        if not conditional(fact) or "guess" in fact.evidence:
            continue
        parts = _parts_of(_role(fact, CONDITION_ROLE).head.surface)
        if not parts:
            continue
        for t in (*parts, fact):
            thoughts.setdefault(_spoken_of(t), t)
        rules.append((tuple((_spoken_of(p), not p.negated) for p in parts),
                      (_spoken_of(fact), not fact.negated), fact))
    asked = _spoken_of(question)
    near, grown = {asked}, True
    while grown:  # what hangs together with what is asked
        grown = False
        for taking, (then, _), _ in rules:
            about = {then, *(a for a, _ in taking)}
            if about & near and not about <= near:
                near |= about
                grown = True
    if asked not in thoughts:
        return None
    rules = [r for r in rules if r[1][0] in near]
    facts = tuple(f for f in told if not conditional(f))
    known = []
    for about in near:
        thought = thoughts[about]
        one = replace(thought, clause_kind="question", focus_role=None, negated=False,
                      evidence=(), dependencies=tuple(
                          d for d in thought.dependencies if d.role != CONDITION_ROLE))
        for kind, answer in moves(one, facts)[:1]:
            if kind == "answer" and not {"guess", "correction"} & set(answer.evidence):
                known.append(((), (about, not answer.negated), answer))
    def least(said, holds) -> list:
        """As few of the records as it still holds by."""
        for one in tuple(said):
            if holds(less := [s for s in said if s is not one]):
                said = less
        return said

    said = [*rules, *known]
    can_be = {so: _way(said, asked, so) for so in (True, False)}
    if None in can_be.values():
        return None  # (there was no time to look through)
    if not any(can_be.values()):
        said = least(said, lambda less: _way(less, asked, True) is False
                     and _way(less, asked, False) is False)
        if not any(asked in {then, *(a for a, _ in taking)} for taking, (then, _), _ in said):
            return None  # (that something else does not go together says nothing of this)
        return Settled(None, _records(said, told))
    if all(can_be.values()):
        return None
    so = can_be[True]
    used = _records(least(said, lambda less: _way(less, asked, not so) is False
                          and _way(less, asked, so)), told)
    return Settled(so, used) if used else None


def _way(said, asked, so: bool) -> bool | None:
    """Whether all that was told goes together with ``asked`` being so (or not); ``None`` where the
    time was out before that was seen."""
    # (each record as what may be so: «если А, то Б» is «не А или Б»)
    told = [frozenset({*((a, not v) for a, v in taking), then}) for taking, then, _ in said]

    def goes(told: list[frozenset], put: frozenset) -> bool | None:
        while put:
            left = []
            for one in told:
                if one & put:
                    continue
                if not (one := frozenset(p for p in one if (p[0], not p[1]) not in put)):
                    return False
                left.append(one)
            told = left
            put = frozenset().union(*(one for one in told if len(one) == 1))
            if any((a, not v) in put for a, v in put):
                return False
        if not told:
            return True
        if not thinking.goes_on():
            return None
        about, be = min(min(told, key=len), key=repr)
        first = goes(told, frozenset({(about, be)}))
        return first if first or first is None else goes(told, frozenset({(about, not be)}))

    return goes(told, frozenset({(asked, so)}))


def _records(said, told) -> tuple[ClauseThought, ...]:
    from debilgi.language.semantic_graph import proposition_key

    keys = {e for _, _, t in said for e in t.evidence if e.startswith("answer_on:")}
    ours = {id(t) for _, _, t in said}
    return tuple(f for f in told if id(f) in ours or f"answer_on:{proposition_key(f)!r}" in keys)


__all__ = ["Settled", "settled"]
