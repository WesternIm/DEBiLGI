"""Whom «он» is in «Сундук не влез в ящик, потому что он большой» (``DEBILGI_THOUGHT_SCENE``).

Both are «он», and no form of a word tells them apart. What happened does: a chest that does not go
into a box is bigger than the box, so the one called big is the chest, and the one called small is
the box. How two things are to one another after what is told of them is seen in a lesson
(``DEBILGI_WHY_LESSON``) of pairs, what happened and how they compare; which quality is the other
side of which comes from the views («больше», «меньше»). Where the lesson has nothing on it, or
says both, nobody is meant for sure.
"""

from __future__ import annotations

import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

ENV_LESSON = "DEBILGI_WHY_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_QUALITY = "predicate_complement"


def _key(thought: ClauseThought) -> tuple:
    return thought.predicate.lemma, thought.negated, frozenset(
        d.role for d in thought.dependencies if d.role in _places(thought))


def _places(thought: ClauseThought) -> dict[str, ConceptArgument]:
    return {d.role: d.argument for d in thought.dependencies if d.argument.head.part_of_speech in {
        "noun", "proper_noun"} and d.role not in {"manner", "time", "unread"}}


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "why_so.txt"


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> dict[tuple, dict[str, set[str]]]:
    """What happened → a quality → the places of those who have more of it than the other."""
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.views import opposite

    learnt: dict = defaultdict(lambda: defaultdict(set))
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        read = [read_thoughts(part, perspective="other") for part in line.split("|")]
        if any(len(t) != 1 for t in read):
            continue
        (told,), (so,) = read
        had = {d.role: d.argument.head.lemma for d in so.dependencies}
        if not {"subject", "comparison", _QUALITY} <= set(had) or so.negated:
            continue
        place = {argument.head.lemma: role for role, argument in _places(told).items()}
        if had["subject"] in place and had["comparison"] in place:
            learnt[_key(told)][had[_QUALITY]].add(place[had["subject"]])
            if other := opposite(had[_QUALITY]):
                learnt[_key(told)][other].add(place[had["comparison"]])
    return {key: dict(ways) for key, ways in learnt.items()}


def meant(happened: ClauseThought, because: ClauseThought,
          among: list[ConceptArgument]) -> ConceptArgument | None:
    """Which of the things of what happened is the one with the quality named as its cause."""
    from debilgi.config import thought_scene_enabled

    quality = next((d.argument.head.lemma for d in because.dependencies
                    if d.role == _QUALITY), None)
    if not thought_scene_enabled() or quality is None or because.negated:
        return None
    path = lesson_path()
    try:
        known = _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None
    of = known.get(_key(happened), {}).get(quality, ())
    found = [argument for role, argument in _places(happened).items()
             if role in of and argument in among]
    return found[0] if len(found) == 1 else None


__all__ = ["meant"]
