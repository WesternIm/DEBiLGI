"""How things stand to one another, and what follows from it (``DEBILGI_THOUGHT_SCENE``).

«Ключ в сумке. Сумка в шкафу.»: the key is in the wardrobe, though nobody said so. Everything told
of where things are is one scene, and a question looks at the scene, not at one line of it. Which
way of standing gives which («левее» seen from the other thing is «правее», what is in a thing is
where that thing is) is in no code: it is seen in a lesson of small told scenes
(``DEBILGI_STANDS_LESSON``) by which thing stands where in what was told and in what follows. A
step shown with several ways of standing alike holds with any («мяч под столом, лампа над столом,
чашка на столе, а стол в комнате»).

Nothing is added to a scene that does not follow from what was told. Where it can be so and
otherwise, there is no answer; where what follows cannot be together, the scene cannot be.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    SemanticDependency,
)

ENV_LESSON = "DEBILGI_STANDS_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
ANY = "*"
_FEW = 3  # shown with so many ways of standing alike, a step holds with any
_MOST = 400  # so many things that follow are more than one question needs


@dataclass(frozen=True, slots=True)
class Way:
    """A way of standing: what is done, by which place of the thought the other thing is tied to
    the first, and the word that ties it."""

    doing: str
    role: str
    word: str


@dataclass(frozen=True, slots=True)
class SceneName:
    """An exact scene endpoint key, distinct from its lexical presentation."""

    identity: tuple
    words: tuple[str, ...] = field(compare=False, hash=False)


Endpoint = str | SceneName


@dataclass(frozen=True, slots=True)
class Stand:
    way: Way
    one: Endpoint
    other: Endpoint
    so: bool = True


@dataclass(frozen=True, slots=True)
class Step:
    """``told``: ways with the places of the things in them; what follows, with its places."""

    told: tuple[tuple[Way, int, int, bool], ...]
    then: tuple[Way, int, int, bool]
    last: bool = False  # nothing goes on from it


def enabled() -> bool:
    from debilgi.config import thought_scene_enabled

    return thought_scene_enabled()


def _name(argument: ConceptArgument) -> Endpoint:
    # Case and preposition belong to the particular relation, not its node.
    # The old one-word keys remain admissible, also for externally supplied
    # Stand objects. Rich endpoints have a tagged, non-string key: joining
    # their spellings with a delimiter would introduce new identity collisions.
    modifiers = tuple(sorted(argument.modifiers, key=lambda w: (w.lemma, w.participant_ref or "")))
    postmodifiers = argument.postmodifiers
    words = tuple(w.lemma for w in (*modifiers, argument.head, *postmodifiers))
    if argument.head.participant_ref is not None:
        # The source already identified the whole participant. Another spelling
        # cannot turn it into a different node, nor identify a different ref.
        return SceneName(("ref", argument.head.participant_ref), words)
    if not (modifiers or postmodifiers):
        return argument.head.lemma

    def token(word):
        return (("ref", word.participant_ref) if word.participant_ref is not None
                else ("lemma", word.lemma))

    return SceneName(("described", argument.head.lemma, tuple(map(token, modifiers)),
                      tuple(map(token, postmodifiers))), words)


def name_words(name: Endpoint) -> tuple[str, ...]:
    """Lexical presentation for questions about an endpoint, never its identity."""
    return name.words if isinstance(name, SceneName) else tuple(name.split())


def stand_of(thought: ClauseThought) -> tuple[Stand, ConceptArgument, ConceptArgument] | None:
    """What a thought tells of how two things stand, and the two; nothing where it tells more."""
    had = {d.role: d.argument for d in thought.dependencies}
    if len(had) != len(thought.dependencies) or "subject" not in had:
        return None
    one = had.pop("subject")
    if set(had) == {"location"}:
        other = had["location"]
        word = other.preposition
        role = "location"
    elif set(had) in ({"comparison", "predicate_complement"}, {"comparison", "manner"}):
        other = had.pop("comparison")
        (how,) = had.values()
        word, role = how.head.lemma, "comparison"
        if other.preposition or how.preposition:
            return None
    elif set(had) == {"manner", "topic"} and had["topic"].preposition:
        # «справа от дивана стоит кресло»
        other = had["topic"]
        word, role = f"{had['manner'].head.lemma} {other.preposition}", "location"
    else:
        return None
    if not word or _name(one) == _name(other):
        return None
    case = other.grammatical_case or dict(other.head.features).get("case")
    if role == "location" and case == "accusative":
        return None  # («на кухню»: it is where it goes, not where it is)
    return Stand(Way(thought.predicate.lemma, role, word), _name(one), _name(other),
                 not thought.negated), one, other


class Lesson:
    def __init__(self, steps: Iterable[Step], shapes: dict[Way, ClauseThought]) -> None:
        steps = tuple(dict.fromkeys(steps))
        self.last = tuple(s for s in steps if s.last)
        self.steps = tuple(s for s in steps if not s.last)
        self.shapes = shapes  # a way of standing → a thought told so
        self.ways = frozenset(w for s in self.steps for w, *_ in (*s.told, s.then) if w != ANY)
        doings: dict = defaultdict(set)
        for way in self.ways:
            if way.doing != "быть" and self.plain(way) != way:
                doings[self.plain(way)].add(way.doing)
        self._whatever_done = frozenset(w for w, of in doings.items() if len(of) >= _FEW)
        self._first: dict = defaultdict(list)
        for step in self.steps:
            for at, (way, *_) in enumerate(step.told):
                self._first[way].append((step, at))

    def also(self, way: Way) -> frozenset[Way]:
        """The ways that say the same as this one, with no doing told («стоит за», «за»)."""
        return frozenset({way, *(s.then[0] for s in self.steps if len(s.told) == 1
                                 and s.told[0][0] == way and s.told[0][1:] == s.then[1:]
                                 and s.then[0].word == way.word and s.then[0].role == way.role)})

    def plain(self, way: Way) -> Way:
        """The way itself, without how a thing stands there («лежит на»: «на»)."""
        return next((w for w in self.also(way) if w != way and w.doing == "быть"), way)

    def heard(self, way: Way) -> Way | None:
        """How a thing stands there, told by any doing: shown with so many doings alike, a place
        holds with any («спит на коробке»: «на коробке»)."""
        if way in self.ways:
            return self.plain(way)
        there = replace(way, doing="быть")
        return there if there in self._whatever_done else None

    def carries(self, way: Way) -> bool:
        """Whether what stands so to a thing goes where that thing goes: it is in the same spot,
        so the thing's standing to others is its own too, and not only what they both are in."""
        return any(len(s.told) == 2 and s.told[0][0] == way and s.told[1][0] == s.then[0]
                   and s.told[1][0] != way and s.then[1:3] == (s.told[0][1], s.told[1][2])
                   for s in self.steps)

    def begun_by(self, way: Way):
        yield from self._first.get(way, ())
        yield from self._first.get(ANY, ())

    def follows(self, told: Iterable[Stand]) -> dict[Stand, tuple[Stand, ...]]:
        """All that is so in a scene → by which told ones."""
        found = {stand: (stand,) for stand in told}
        by_one, by_other = defaultdict(list), defaultdict(list)
        for stand in found:
            by_one[stand.one].append(stand)
            by_other[stand.other].append(stand)
        new = list(found)
        while new and len(found) < _MOST:
            stand = new.pop(0)
            for step, at in self.begun_by(stand.way):
                way, one, other, so = step.told[at]
                if so != stand.so:
                    continue
                things = {one: stand.one, other: stand.other}
                fits = [(things, stand)]
                if len(step.told) == 2:
                    way, one, other, so = step.told[1 - at]
                    near = by_one[things[one]] if one in things else by_other[things[other]]
                    fits = [({**things, one: s.one, other: s.other}, s) for s in near
                            if s.so == so and way in (ANY, s.way)
                            and things.get(one, s.one) == s.one
                            and things.get(other, s.other) == s.other]
                for named, second in fits:
                    way, one, other, so = step.then
                    if way == ANY or named[one] == named[other]:
                        continue
                    then = Stand(way, named[one], named[other], so)
                    if then in found:
                        continue
                    found[then] = tuple(dict.fromkeys((*found[stand], *found[second])))
                    by_one[then.one].append(then)
                    by_other[then.other].append(then)
                    new.append(then)
        for stand in list(found):
            for step in self.last:
                way, one, other, so = step.told[0]
                if way == stand.way and so == stand.so:
                    named = {one: stand.one, other: stand.other}
                    way, one, other, so = step.then
                    found.setdefault(Stand(way, named[one], named[other], so), found[stand])
        return found


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "stands.txt"


def lesson() -> Lesson | None:
    path = lesson_path()
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of

    shown, shapes, not_so = [], {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        told, then = line.split("|")
        read = [read_thoughts(s, perspective="other") for s in (
            *sentences_of(told), then.lstrip("?!. "))]
        stands = [stand_of(t[0]) if len(t) == 1 else None for t in read]
        if None in stands:
            continue
        for (stand, *_), (thought,) in zip(stands, read, strict=True):
            shapes.setdefault(stand.way, thought)
        places: dict[Endpoint, int] = {}
        *before, after = [
            (s.way, places.setdefault(s.one, len(places)),
             places.setdefault(s.other, len(places)), s.so) for s, *_ in stands]
        if then.startswith("?"):
            not_so.append(Step(tuple(before), after))
        else:
            shown.append(Step(tuple(before), (*after[:3], after[3] and not then.startswith("!")),
                              then.startswith(".")))
    return Lesson((*shown, *_with_any(shown, not_so)), shapes)


def _with_any(shown: list[Step], not_so: list[Step]) -> list[Step]:
    """Steps that hold whatever the way of one of their lines is."""
    alike: dict = defaultdict(set)
    for step in shown:
        for at, (way, *places) in enumerate(step.told):
            if len(step.told) > 1:
                told = list(step.told)
                told[at] = (ANY, *places)
                alike[Step(tuple(told), step.then)].add(way)
    return [step for step, ways in alike.items() if len(ways) >= _FEW and not any(
        no.then == step.then and all(way in (ANY, was) and tuple(places) == tuple(had) for (
            way, *places), (was, *had) in zip(step.told, no.told, strict=True))
        for no in not_so if len(no.told) == len(step.told))]


@dataclass(frozen=True)
class Scene:
    """What follows of the things asked about, and what of it cannot be together with the rest."""

    facts: tuple[ClauseThought, ...] = ()
    clash: ClauseThought | None = None
    gone: tuple[ClauseThought, ...] = ()  # told so, and since then put elsewhere


def seen_in(question: ClauseThought, facts: tuple[ClauseThought, ...],
            before: tuple[ClauseThought, ...] = ()) -> Scene:
    """What follows of how the things asked about stand, each as a thought that names the facts it
    rests on; nothing where the question is of something else. ``before``: all that was told,
    also what is so no more. What followed from it then and does not now is so no more either, by
    a guess: the pup was in the car as long as its basket was."""
    known = lesson() if enabled() else None
    if known is None:
        return Scene()
    asked = stand_of(question)
    if asked is None or known.plain(asked[0].way) not in known.ways:
        return _of_one(question, facts, known)
    way, wanted = asked[0].way, known.also(asked[0].way)
    told, things, gone = _told(facts, known)
    found = known.follows(_near(asked[0], told))
    out, clash = [], None
    for stand, by in found.items():
        if stand.way not in wanted or stand in told and stand_of(told[stand])[0].way == way:
            continue
        thought = _made(stand, way, [told[b] for b in by], things, known)
        if replace(stand, so=not stand.so) in found and stand.so:
            clash = clash or thought
        out.append((stand, thought))
    if question.focus_role is None and any(
            just := [(s, t) for s, t in out if (s.one, s.other) == (asked[0].one, asked[0].other)]):
        out = just  # whether it is so is asked, not all that is
    out = [t for _, t in out]
    was, things_then, _ = _told(before, known)
    if was and question.focus_role is None:
        then = known.follows(_near(asked[0], was))
        for stand, by in then.items():
            if stand.so and stand.way in wanted and stand not in found and replace(
                    stand, so=False) not in found and {stand.one, stand.other} == {
                        asked[0].one, asked[0].other}:
                thought = _made(replace(stand, so=False), way, [was[b] for b in by],
                                things_then, known)
                out.append(replace(thought, evidence=(*thought.evidence, "guess")))
    return Scene(tuple(out), clash, gone)


def so_no_more(facts: Iterable[ClauseThought]) -> tuple[ClauseThought, ...]:
    """What was told of where things are, and is so no more after what was done since."""
    known = lesson() if enabled() else None
    return _told(facts, known)[2] if known else ()


def _of_one(question: ClauseThought, facts: tuple[ClauseThought, ...], known: Lesson) -> Scene:
    """What is asked of one thing («Где ящик?») is answered by what was told of it; only whether
    it can be so at all, and is still so, is seen here."""
    names = {_name(d.argument) for d in question.dependencies if d.role != question.focus_role}
    told, things, gone = _told(facts, known)
    near = [s for s in told if names & {s.one, s.other}]
    if not near:
        return Scene(gone=gone)
    found = known.follows(_near(near[0], told))
    for stand, by in found.items():
        if stand.so and names & {stand.one, stand.other} and replace(stand, so=False) in found:
            return Scene(clash=_made(stand, stand.way, [told[b] for b in by], things, known))
    return Scene(gone=gone)


def _told(facts: Iterable[ClauseThought], known: Lesson) -> tuple[dict, dict, tuple]:
    """How things are told to stand, the last word on each; the things; and what is so no more."""
    from debilgi.language.aftermath import FOLLOWS, asserted
    from debilgi.language.semantic_graph import proposition_key

    told, things, gone = {}, {}, []
    lines: dict[Stand, list[ClauseThought]] = defaultdict(list)  # each time it was told so
    for fact in facts:
        # Derived effects retain their guess marker in _made.
        if not asserted(fact) and FOLLOWS not in fact.evidence:
            continue
        if fact.clause_kind == "statement" and (got := stand_of(fact)) is not None and (
                there := known.heard(got[0].way)) is not None:
            stand, one, other = got
            if stand.way not in known.ways:
                if not stand.so:
                    continue  # («не спит на полке»: it may well be there)
                fact = replace(fact, evidence=(
                    *fact.evidence, "guess", f"answer_on:{proposition_key(fact)!r}"))
            stand = replace(stand, way=there)
            if FOLLOWS in fact.evidence and stand.so and stand not in told:
                # it was put there: where it was, and what was beside it, is so no more
                left = [s for s in told if s.one == stand.one or (
                    s.other == stand.one and not known.carries(s.way))]
                for s in left:
                    del told[s]
                    gone += lines.pop(s)
            if told.pop(other_way := replace(stand, so=not stand.so), None) is not None:
                gone += lines.pop(other_way)
            lines[stand].append(fact)
            told[stand] = fact
            things.setdefault(stand.one, one)
            things.setdefault(stand.other, other)
    return told, things, tuple(gone)


def _made(stand: Stand, way: Way, sources: list[ClauseThought], things: dict,
          known: Lesson) -> ClauseThought:
    from debilgi.language.semantic_graph import proposition_key

    return replace(
        _told_so(known.shapes[way], things[stand.one], things[stand.other]),
        negated=not stand.so, confidence=min(t.confidence for t in sources),
        evidence=tuple(dict.fromkeys(("rule:applied", *(e for t in sources for e in (
            [m for m in t.evidence if m == "guess" or m.startswith("answer_on:")] or [
                f"answer_on:{proposition_key(t)!r}"]))))))


def _near(asked: Stand, told: dict) -> list[Stand]:
    """The told ones of the things that are tied, through any others, to those asked about."""
    tied: dict = defaultdict(list)
    for stand in told:
        tied[stand.one].append(stand)
        tied[stand.other].append(stand)
    seen, ahead, near = set(), [n for n in (asked.one, asked.other) if n in tied], {}
    while ahead and len(near) < _MOST // 4:
        name = ahead.pop(0)
        if name in seen:
            continue
        seen.add(name)
        for stand in tied[name]:
            near[stand] = None
            ahead += [stand.one, stand.other]
    return list(near)


def _told_so(shape: ClauseThought, one: ConceptArgument, other: ConceptArgument) -> ClauseThought:
    """The thought of a lesson with other things in it, each in the form its place has."""
    from debilgi.language.aftermath import Place, _put

    def put(thing: ConceptArgument, like: ConceptArgument) -> ConceptArgument:
        case = like.grammatical_case or dict(like.head.features).get("case")
        return _put(thing, Place("", None, like.preposition, case))

    return replace(shape, dependencies=tuple(
        SemanticDependency(d.role, put(one, d.argument)) if d.role == "subject" else
        SemanticDependency(d.role, put(other, d.argument)) if d.role in {
            "location", "comparison"} else d for d in shape.dependencies), source_event_id=None)


__all__ = ["Endpoint", "Lesson", "Scene", "SceneName", "Stand", "Way", "lesson", "name_words",
           "seen_in", "so_no_more", "stand_of"]
