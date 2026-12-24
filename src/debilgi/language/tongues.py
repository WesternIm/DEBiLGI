"""A line in another language, understood as the same thought (``DEBILGI_THOUGHT_TONGUES``).

``marks.LanguageMarks`` finds out from a few translated lines which marks of a language show who
does what to whom. Here that is put to use in talk: a line most of whose words no Russian has is
given to every language there is a lesson of (``books/book.tongues.tsv``: the same everyday phrases
side by side, one column to a language), and the one whose lesson says most of its words reads
it. What comes out is told in the agent's own concepts, so what was told in one language answers
what is asked in another. A language is added by a column, and no code knows which there are.
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache

from debilgi.language.morphology import (
    DEFAULT_MORPHOLOGY,
    deictic_counterpart,
    person_cell,
)
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.structured_utterance import SemanticTime

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_OURS = "ru"  # the column every other one is understood by
_OWN = 0.5  # with so many words of its own the line is Russian


def enabled() -> bool:
    from debilgi.config import thought_tongues_enabled

    return thought_tongues_enabled()


@lru_cache(maxsize=1)
def _columns() -> dict[str, tuple[str, ...]]:
    from debilgi.language.distributional import ready_book

    path = ready_book("book.tongues.tsv")
    if not path.is_file():
        return {}
    lines = [line.split("\t") for line in path.read_text("utf-8").splitlines() if line]
    return {column[0]: column[1:] for column in zip(*lines, strict=True)}


@lru_cache(maxsize=1)
def _met() -> dict[str, frozenset[str]]:
    """The words the lesson of each language has."""
    return {name: frozenset(_said(" ".join(lines))) for name, lines in _columns().items()
            if name != _OURS}


@lru_cache(maxsize=16)
def lesson(name: str):
    """A language learned from its column, the first time somebody speaks it."""
    from debilgi.language.marks import LanguageMarks, telling_in_russian

    columns = _columns()
    return LanguageMarks.learn([(line, telling_in_russian(told)) for told, line in zip(
        columns[_OURS], columns[name], strict=True)])


def lessons() -> dict:
    """The languages there is a lesson of, each learned from its column."""
    return {name: lesson(name) for name in _met()}


def _said(line: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(line)]


@lru_cache(maxsize=4096)
def _russian(word: str) -> bool:
    return DEFAULT_MORPHOLOGY.knows(word.casefold())


def _speak(line: str) -> list[str]:
    """The languages a line may be in, the one that has met most of its words first; none where
    it is Russian. Another language has it when most of its words are no Russian ones, or when
    some are not and every other is met in that language too («Ит не ішеді?»: «не» is a word of
    both) or is a name."""
    words = _WORD.findall(line)
    ours = [w.casefold() for w in words if _russian(w.casefold()) and w[0].islower()]
    if len(words) < 2 or all(_russian(w.casefold()) for w in words):
        return []
    few = sum(_russian(w.casefold()) for w in words) < _OWN * len(words)
    met = {name: sum(w.casefold() in known for w in words) for name, known in _met().items()}
    return sorted((name for name, n in met.items() if n and (
        few or all(w in _met()[name] for w in ours))), key=lambda name: -met[name])


def is_strange(line: str) -> bool:
    return bool(_speak(line))


def read(line: str, perspective: str = "user") -> tuple[ClauseThought, ...]:
    for name in _speak(line):
        thought = lesson(name).read(line)
        # what is done must be a doing the agent knows
        done = thought and _russian(thought.predicate.lemma) and DEFAULT_MORPHOLOGY.best(
            thought.predicate.lemma)
        if done and (done.part_of_speech == "verb" or lesson(name).states
                     and thought.predicate.lemma in lesson(name).states):
            return (_in_full(thought, name, perspective),)
    return ()


def _in_full(thought: ClauseThought, name: str, perspective: str) -> ClauseThought:
    """The concepts a lesson gave, each as the Russian word it is, seen from the agent's side; a
    word of its own stays."""
    def word(w: ConceptLexeme, role: str) -> ConceptLexeme:
        turned = deictic_counterpart(w.lemma, possessives=True, inclusive_possessives=False) if (
            perspective == "user") else None
        if turned or person_cell(w.lemma):
            w = replace(w, lemma=turned or w.lemma, surface=turned or w.lemma)
            cell = person_cell(w.lemma)
            return replace(w, features=(("case", "nominative"), ("person", cell[0]))) if (
                cell and cell[2] == "personal" and role == "subject") else w
        r = DEFAULT_MORPHOLOGY.best(w.lemma) if _russian(w.lemma) else None
        if r is None or w.part_of_speech not in {"noun", "adjective"} or (
                r.part_of_speech != w.part_of_speech):
            # («İzmir'de» is said without the ending that showed its place)
            ending = len(w.surface.casefold()) - len(w.lemma)
            return w if r is not None or role == "predicate" else replace(
                w, surface=w.surface[:len(w.surface) - max(ending, 0)].rstrip("'’"), features=(
                    ("animacy", "animate" if role == "subject" else "inanimate"),
                    ("indeclinable", "true")))
        features = {k: v for k, v in (("animacy", r.animacy), ("gender", r.gender),
                                      ("number", "singular")) if v}
        return replace(w, surface=w.lemma, features=tuple(sorted(features.items())))

    def argument(a: ConceptArgument, role: str) -> ConceptArgument:
        return replace(a, head=word(a.head, role), modifiers=tuple(
            word(m, "kind") for m in a.modifiers))

    said = tuple(replace(d, argument=argument(d.argument, d.role)) for d in thought.dependencies)
    whole = replace(thought, evidence=(*thought.evidence, f"tongue:{name}"), dependencies=said)
    is_one = DEFAULT_MORPHOLOGY.best(thought.predicate.lemma)
    if is_one.part_of_speech == "verb":
        return whole
    # what someone is («Ali doktor») is thought of as in Russian: he is that
    being = word(replace(thought.predicate, part_of_speech=is_one.part_of_speech), "being")
    return replace(
        whole, predicate=ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
        predicate_class="copular", semantic_time=SemanticTime(tense="present"),
        dependencies=(*said, SemanticDependency("predicate_complement", ConceptArgument(
            being, grammatical_case="nominative"))))


__all__ = ["enabled", "is_strange", "lesson", "lessons", "read"]
