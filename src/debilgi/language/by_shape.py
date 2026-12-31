"""What the shape of a line tells with no doing named (``DEBILGI_THOUGHT_SHAPE``).

«Пётр Иванов (3 мая 1863, Тверь — 1944, Париж) — художник, гравёр» tells four things, and only the
last has a sign that the careful reading knows. What each side of the dash in such a bracket means
was learnt from articles that tell it once more in words (``scripts/offline/learnt/heads.py``), so
each side is said to himself as a plain line and read like any other. A row after the dash is read
one by one: he is an artist, and he is an engraver.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import replace

from debilgi.language import voices
from debilgi.language.morphology import DEFAULT_MORPHOLOGY

SHAPE = "by_shape"
_INNER = re.compile(r"\s*\([^()]*\)|\s*\[[^\[\]]*\]")
_DASH = re.compile(r"\s+[—–-]\s+")
_ROW = re.compile(r",\s+|\s+и\s+")
_WHEN = re.compile(r"\d{3,4}")
_MOST = 6  # so many of a row are read


def _dated(piece: str) -> str:
    when = _INNER.sub("", piece).strip(" .")
    return f"{when} года" if re.search(r"\d{3,4}$", when) else when


def sides(line: str) -> Iterator[tuple[str, str, str]]:
    """Of the head's bracket: (the doing its side means, when, where)."""
    if (told := voices.head(line)) is None:
        return
    start, dash, end = told
    for side, inside in (("before", line[start + 1:dash]), ("after", line[dash + 1:end])):
        does = voices.means(side)
        parts = [part.strip() for part in _INNER.sub("", inside).split(",")]
        at = next((i for i, part in enumerate(parts) if _WHEN.search(part)), None)
        # (what stands before the date is no part of it: a name in another tongue, a title)
        if does and at is not None:
            yield does, _dated(parts[at].rsplit(";", 1)[-1]), ", ".join(filter(None, parts[at + 1:]))


def told(line: str, read: Callable[[str], tuple]) -> tuple:
    """The thoughts of a line with such a shape, or none."""
    bare = line.strip()
    head = voices.head(bare)
    name = _INNER.sub("", bare[:head[0]] if head else _DASH.split(bare, maxsplit=1)[0]).strip()
    found: list = []
    if not name or len(name.split()) > 7:
        return ()
    for does, when, where in sides(bare):
        for gender in ("masculine", "feminine"):
            said = DEFAULT_MORPHOLOGY.inflect(does, tense="past", number="singular", gender=gender)
            thoughts = [t for t in read(f"{name} {said} {when}.") if t.clause_kind == "statement"
                        and t.predicate.lemma == does and {d.role for d in t.dependencies} >= {
                            "subject", "time"}] if said else []
            if thoughts:
                found += [_put(t, where) for t in thoughts[:1]]
                break
    past = _INNER.sub("", bare[:head[0]] + bare[head[2] + 1:] if head else bare)
    if len(sides_ := _DASH.split(past, maxsplit=1)) == 2 and sides_[0].strip():
        who = next((d.argument for t in (*found, *read(f"{name} жил.")) for d in t.dependencies
                    if d.role == "subject" and d.argument.head.lemma != "ты"), None)
        for one in _ROW.split(sides_[1].strip(" ."))[:_MOST]:
            thoughts = read(f"{sides_[0].strip()} — {one.strip()}.")
            if not thoughts and who is not None:  # (a name of many words is no hindrance to it)
                thoughts = tuple(replace(t, dependencies=tuple(
                    replace(d, argument=who) if d.role == "subject" else d for d in t.dependencies))
                    for t in read(f"Он — {one.strip()}."))
            good = [t for t in thoughts if any(
                d.role == "predicate_complement" for d in t.dependencies)
                and t.clause_kind == "statement"]
            if not good or len(good) != len(thoughts):
                break  # (from here on something else is told)
            found += good
    return tuple(replace(t, evidence=(*t.evidence, SHAPE)) for t in dict.fromkeys(found))


def _put(thought, where: str):
    """The same with the place, as it was written."""
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    if not where:
        return thought
    town, *wider = [one.strip() for one in where.split(",")]
    return replace(thought, dependencies=(*thought.dependencies, SemanticDependency(
        "location", ConceptArgument(
            ConceptLexeme(town.casefold(), town, "noun"),
            postmodifiers=tuple(ConceptLexeme(one.casefold(), one, "noun") for one in wider)))))


__all__ = ["SHAPE", "sides", "told"]
