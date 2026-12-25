"""Induce a local decision context from contrasts. No persistent model or subject vocabulary."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from debilgi.language import thinking


@dataclass(frozen=True)
class Observation:
    case: str
    aspect: str
    value: str
    source: str


@dataclass(frozen=True)
class View:
    """One minimal set of distinctions and the precedents still compatible with it."""

    aspects: frozenset[str]
    compatible: tuple[str, ...]
    missing: frozenset[str]
    outcomes: frozenset[str]


@dataclass(frozen=True)
class Review:
    views: tuple[View, ...] = ()
    guess: str | None = None
    ask: str | None = None
    conflict: tuple[str, ...] = ()
    evidence: tuple[Observation, ...] = ()
    uncovered: bool = False
    stopped: bool = False


def _minimal(contrasts):
    """Incremental minimal hitting sets of the decision-relative discernibility matrix."""
    frontier = {frozenset()}
    for differences in sorted(contrasts, key=len):
        candidates = set()
        for view in frontier:
            if not thinking.goes_on():
                return None
            if view & differences:
                candidates.add(view)
            else:
                candidates.update(view | {a} for a in differences)
        frontier = set()
        for view in sorted(candidates, key=len):
            if not thinking.goes_on():
                return None
            if not any(other < view for other in frontier):
                frontier.add(view)
    return sorted(frontier, key=lambda v: (len(v), sorted(v)))


def review(
    observations: Iterable[Observation],
    case: str,
    goal: str,
    *,
    require: frozenset[str] = frozenset(),
) -> Review:
    """Recompute on the speaker's current evidence. A guess is never a new observation.

    An absent value is unknown. A multi-valued column cannot justify a functional
    dependency. Only a column observed for each labelled case may distinguish it.
    """
    rows = defaultdict(lambda: defaultdict(set))
    evidence = []
    for fact in observations:
        if not thinking.goes_on():
            return Review(stopped=True)
        rows[fact.case][fact.aspect].add(fact.value)
        evidence.append(fact)
    target = rows[case]
    labelled = {c: r for c, r in rows.items() if goal in r}
    if goal in target and len(target[goal]) == 1:
        return Review()
    inconsistent = tuple(c for c, r in labelled.items() if len(r[goal]) != 1)
    if inconsistent:
        return Review(
            conflict=inconsistent[:1],
            evidence=tuple(f for f in evidence if f.case in inconsistent and f.aspect == goal),
        )
    if not labelled:
        return Review()
    y = {c: next(iter(r[goal])) for c, r in labelled.items()}
    if len(set(y.values())) < 2:
        return Review()
    common = set.intersection(*(set(row) for row in labelled.values())) - {goal}
    features = sorted(a for a in common if all(len(r[a]) == 1 for r in labelled.values()))
    if not features:
        return Review()
    contrasts = set()
    for i, j in combinations(labelled, 2):
        if not thinking.goes_on():
            return Review(stopped=True)
        if y[i] == y[j]:
            continue
        diff = frozenset(a for a in features if rows[i][a] != rows[j][a])
        if not diff:
            return Review(
                conflict=(i, j),
                evidence=tuple(
                    f
                    for f in evidence
                    if f.case in (i, j) and (f.aspect == goal or f.aspect in features)
                ),
            )
        contrasts.add(diff)
    frames = _minimal(contrasts)
    if frames is None:
        return Review(stopped=True)
    # A stated priority must itself belong to an explanatory set.
    frames = [f for f in frames if require <= f]
    if not frames:
        return Review(uncovered=True)
    relevant = set.union(*(set(f) for f in frames))
    grounds = tuple(
        f
        for f in evidence
        if (f.case == case or f.case in labelled) and (f.aspect == goal or f.aspect in relevant)
    )
    if any(len(target.get(a, ())) > 1 for a in relevant):
        return Review(conflict=(case,), evidence=grounds)
    views = []
    splits = defaultdict(set)
    for frame in frames:
        if not thinking.goes_on():
            return Review(stopped=True)
        missing = frame - target.keys()
        possible = tuple(
            c for c, r in labelled.items() if all(target[a] == r[a] for a in frame - missing)
        )
        outcomes = frozenset(y[c] for c in possible)
        views.append(View(frame, possible, frozenset(missing), outcomes))
        for i, j in combinations(possible, 2):
            if not thinking.goes_on():
                return Review(stopped=True)
            if y[i] != y[j]:
                for a in missing:
                    if rows[i][a] != rows[j][a]:
                        splits[a].add((i, j))
    # Score a question by distinct rival pairs it separates, not by how many
    # alternative descriptions happened to contain the same contrast.
    best = max(sorted(splits), key=lambda a: len(splits[a]), default=None)
    if best is None:
        # A partial match may favor a single outcome while still relying on
        # unverified premises. Verify one instead of assuming it holds.
        best = min((a for v in views if v.compatible for a in v.missing), default=None)
    outcomes = {v for view in views for v in view.outcomes}
    uncovered = any(not view.compatible for view in views)
    guess = (
        next(iter(outcomes))
        if (not uncovered and len(outcomes) == 1 and all(not view.missing for view in views))
        else None
    )
    return Review(tuple(views), guess, best, evidence=grounds, uncovered=uncovered)


def discover(observations: Iterable[Observation], case: str) -> dict[str, Review]:
    """Propose unknown targets connected to this case, without asserting a goal."""
    facts = tuple(observations)
    given = {f.aspect for f in facts if f.case == case}
    proposals = {}
    for aspect in sorted({f.aspect for f in facts} - given):
        if not thinking.goes_on():
            return {}
        result = review(facts, case, aspect)
        if result.stopped:
            return {}
        if result.views and not result.uncovered and all(v.aspects & given for v in result.views):
            proposals[aspect] = result
    return proposals
