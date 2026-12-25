"""Whose a thing is («Чей телефон лежит на столе?», «Чья это машина?»): asked of the one told
beside the thing («телефон Маши», «мой зонт») or of the one it belongs to."""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.productive_nlg import ConceptArgument, ConceptLexeme, SemanticDependency

WHOSE, _THIS = "чей", "это"
_MINE = frozenset({"мой", "твой", "наш", "ваш", "его", "ее", "её", "их"})
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def _asks(argument: ConceptArgument) -> bool:
    return any(m.lemma == WHOSE for m in argument.modifiers)


def owner(argument: ConceptArgument) -> tuple[ConceptLexeme, ...]:
    """«телефон |Маши|», «|твой| зонт»; nothing where nobody is told."""
    return tuple(m for m in argument.modifiers if m.lemma in _MINE) or tuple(
        m for m in argument.postmodifiers if dict(m.features).get("animacy") == "animate"
        or m.entity_kind)


def read(line: str, read_rest) -> tuple:
    """«Чей это телефон?», «Чья машина?», «Это телефон Маши.»: nothing is done in the line."""
    words = _WORD.findall(line)
    low = [w.casefold() for w in words]
    if len(words) < 2 or re.search(r"[^\w\s.?!-]", line):
        return ()
    if low[0] == _THIS and "?" not in line and "не" not in low:
        # the other way round it is plain what is said of what
        found = read_rest(f"{words[0]} не {' '.join(words[1:])}.")
        return tuple(replace(t, negated=False) for t in found) if len(found) == 1 and (
            _is_this(found[0]) and found[0].negated and owner(
                found[0].dependencies[1].argument)) else ()
    at = next((i for i, w in enumerate(low[:3]) if _lemma(w) == WHOSE), None)
    if at is None or "?" not in line:
        return ()
    rest = [w for i, w in enumerate(words) if i != at and low[i] != _THIS]
    if at > 1 or not rest or len(rest) > 3:
        return ()
    found = read_rest(f"Это не {' '.join(rest)}.")
    if len(found) != 1 or not _is_this(found[0]) or not found[0].negated:
        return ()
    return (replace(found[0], negated=False, clause_kind="question",
                    focus_role="predicate_complement", dependencies=(
                        found[0].dependencies[0], _marked(found[0].dependencies[1]))),)


def _lemma(word: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    best = DEFAULT_MORPHOLOGY.best(word)
    return word if best is None else best.lemma


def _is_this(thought) -> bool:
    deps = thought.dependencies
    return thought.predicate.lemma == "быть" and [d.role for d in deps] == [
        "subject", "predicate_complement"] and deps[0].argument.head.lemma == _THIS


def _marked(dep: SemanticDependency) -> SemanticDependency:
    return replace(dep, argument=replace(dep.argument, modifiers=(
        ConceptLexeme(WHOSE, WHOSE, "adjective", tuple(
            (k, v) for k, v in dep.argument.head.features if k in {"gender", "number", "case"})),
        *dep.argument.modifiers)))


def focused(thought):
    """«Чей кот спит?» asks of the cat, not whether one sleeps."""
    if thought.clause_kind != "question" or thought.focus_role is not None:
        return thought
    role = next((d.role for d in thought.dependencies if _asks(d.argument)), None)
    return thought if role is None else replace(thought, focus_role=role)


def asked(question) -> bool:
    return any(d.role == question.focus_role and _asks(d.argument) for d in question.dependencies)


def fits(question, fact) -> bool:
    """Whether what was told may answer: of the same thing, and whose it is."""
    thing = next((d.argument for d in question.dependencies
                  if d.role == question.focus_role and _asks(d.argument)), None)
    return thing is None or any(
        d.role == question.focus_role and d.argument.head.lemma == thing.head.lemma
        and owner(d.argument) for d in fact.dependencies)


def told_beside(question, facts) -> tuple:
    """«Чей это телефон?»: whose any telephone told of is («Телефон Маши лежит на столе», «Телефон
    принадлежит Маше», «У Маши есть телефон»), as thoughts of their own."""
    from debilgi.language.aftermath import FOLLOWS
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.semantic_graph import proposition_key

    if question.focus_role != "predicate_complement" or not _is_this(question):
        return ()
    thing = question.dependencies[1].argument
    if not _asks(thing):
        return ()
    found = {}
    for fact in facts:
        if fact.clause_kind != "statement" or fact.negated or "indefinite" in fact.evidence:
            continue
        roles = {d.role: d.argument for d in fact.dependencies}
        for role, told in roles.items():
            if told.head.lemma != thing.head.lemma:
                continue
            own = owner(told)
            has = roles.get("indirect_object") if fact.predicate.lemma == "принадлежать" else (
                roles.get("topic") if fact.predicate.lemma == "быть" else None)
            if not own and has is not None and role == "subject":
                form = DEFAULT_MORPHOLOGY.inflect(has.head.lemma, case="genitive")
                own = (replace(has.head, surface=form, features=tuple(sorted({
                    **dict(has.head.features), "case": "genitive"}.items()))),) if form else ()
            if own:
                named = replace(
                    thing, modifiers=tuple(m for m in own if m.lemma in _MINE),
                    postmodifiers=tuple(m for m in own if m.lemma not in _MINE))
                found.setdefault(tuple(m.lemma for m in own), replace(
                    question, clause_kind="statement", focus_role=None, dependencies=(
                        question.dependencies[0],
                        SemanticDependency("predicate_complement", named)),
                    evidence=(FOLLOWS, "rule:applied", f"answer_on:{proposition_key(fact)!r}"),
                    confidence=fact.confidence))
    return tuple(found.values())


__all__ = ["WHOSE", "asked", "fits", "focused", "owner", "read", "told_beside"]
