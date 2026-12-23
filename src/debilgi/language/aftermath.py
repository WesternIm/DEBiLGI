"""What a doing leaves behind it (``DEBILGI_THOUGHT_APPLY``): «Мария пошла в сад» → «Мария в саду».

Nothing about moving or taking is written here. A lesson of small told cases gives lines and what is
so after them; which of the things in the line comes where in what follows, and with which small
word, is seen from the cases. A way of telling (the same places filled in the same forms) that goes
one way with every doing it was met with is taken to go so with a new one, as a guess. Where it goes
differently with different doings («посмотрел в окно» leaves no one in the window), each is known
by its own cases only. With no lesson nothing follows.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, SemanticDependency

ENV_LESSON = "DEBILGI_AFTERMATH_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_ENOUGH = 3  # so many different doings that all go one way speak for a new one
# they may stand by any doing and are looked at only where a case hangs on them
_BESIDES = frozenset({"manner", "time", "frequency", "degree", "topic", "indirect_object"})
_NOTHING = None
FOLLOWS = "follows"


@dataclass(frozen=True)
class Place:
    """One place of what follows: which thing of the line stands there, and in what form."""

    role: str
    of: str | None  # the role it had in the line; ``None``: a word of its own («дома»)
    preposition: str | None = None  # ``=``: the one it was said with
    case: str | None = None
    word: ConceptArgument | None = field(default=None, compare=False)
    lemma: str = ""


@dataclass(frozen=True)
class After:
    """What follows: a state with its places, or (``undoes``) that what was so is so no more."""

    places: tuple[Place, ...] = ()
    negated: bool = False
    undoes: str | None = None  # the role in the line of whatever it was so of
    like: ClauseThought | None = field(default=None, compare=False)


def _case(argument: ConceptArgument) -> str | None:
    return argument.grammatical_case or dict(argument.head.features).get("case")


def _one_word(one: ConceptArgument, other: ConceptArgument) -> bool:
    """«в парк» and «в парке» are of one word, though each alone may be read as another."""
    if one.head.lemma == other.head.lemma:
        return True
    may = [{r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(a.head.surface.casefold())
            if r.part_of_speech == "noun"} for a in (one, other)]
    return bool(may[0] & may[1])


def _said_of(thought: ClauseThought) -> dict[str, ConceptArgument]:
    return {d.role: d.argument for d in thought.dependencies}


def _when(thought: ClauseThought) -> tuple:
    of = dict(thought.predicate.features)
    return of.get("tense"), of.get("aspect")


def _is_state(thought: ClauseThought) -> bool:
    return (thought.predicate.lemma == "быть" and thought.clause_kind == "statement"
            and dict(thought.predicate.features).get("tense", "present") == "present")


def _seen(doing: ClauseThought, state: ClauseThought, before) -> tuple[tuple, After] | None:
    """How ``state`` comes of ``doing`` in one case, and the way of telling it comes of."""
    from debilgi.language.semantic_graph import proposition_key

    had, places, hangs_on = _said_of(doing), [], {}
    if state.negated and any(proposition_key(replace(state, negated=False)) == proposition_key(b)
                             for b in before):
        thing = _said_of(state).get("subject")
        of = next((r for r, a in had.items() if thing and _one_word(a, thing)), None)
        return None if of is None else (_way(doing, {}), After(undoes=of, negated=True))
    for role, argument in _said_of(state).items():
        of = next((r for r, a in had.items() if _one_word(a, argument)), None)
        if of is None:
            places.append(Place(role, None, word=argument, lemma=argument.head.lemma))
            continue
        same = had[of].preposition == argument.preposition is not None
        places.append(Place(role, of, "=" if same else argument.preposition, _case(argument)))
        if had[of].preposition and not same:
            hangs_on[of] = had[of].preposition
        elif of in _BESIDES:
            hangs_on[of] = ""
    if any(p.of is None for p in places):  # («домой» → «дома»: it hangs on the very word)
        hangs_on |= {r: a.head.lemma for r, a in had.items()
                     if r != "subject" and r not in {p.of for p in places}}
    return _way(doing, hangs_on), After(tuple(sorted(places, key=lambda p: p.role)),
                                        state.negated, like=state)


def _way(doing: ClauseThought, hangs_on: dict[str, str]) -> tuple:
    """A way of telling: the time of it and its places, with what it hangs on named."""
    return (_when(doing), tuple(sorted(
        (role, hangs_on.get(role), _case(a) if a.preposition or role in hangs_on else None)
        for role, a in _said_of(doing).items() if role not in _BESIDES or role in hangs_on)))


def _ways(doing: ClauseThought) -> list[tuple]:
    """Every way of telling a line may be of, the one that hangs on most first."""
    found = [{}]
    for role, a in _said_of(doing).items():
        if role != "subject":
            found += [{**f, role: on} for f in found for on in {
                a.preposition or "", a.head.lemma, *([""] if role in _BESIDES else [])}]
    ways = [_way(doing, f) for f in sorted(found, key=len, reverse=True)]
    return list(dict.fromkeys(ways))


@dataclass(frozen=True)
class Lesson:
    known: dict  # way of telling → doing → what follows
    shared: dict  # way of telling → what follows whatever the doing, where all went one way

    def after(self, doing: ClauseThought, alike=None) -> tuple[After, bool] | None:
        """What follows of a doing, and whether that is only a guess."""
        guess = None
        for way in _ways(doing):
            by = self.known.get(way)
            if by is None:
                continue
            if doing.predicate.lemma in by:
                follows = by[doing.predicate.lemma]
                return None if follows is _NOTHING else (follows, False)
            if guess is None and (all_so := self.shared.get(way)) is not None:
                guess = all_so
            if guess is None and alike is not None:
                near = {follows for verb, follows in by.items()
                        if alike(doing.predicate.lemma, verb)}
                guess = near.pop() if len(near) == 1 else None
        return None if guess is None else (guess, True)


def learn(cases) -> Lesson:
    """``cases``: (the thoughts of a story, the state asked of, whether it is so after it)."""
    met: dict = defaultdict(lambda: defaultdict(set))
    for story, state, so in cases:
        *before, doing = story
        if (seen := _seen(doing, state, before)) is not None:
            way, follows = seen
            met[way][doing.predicate.lemma].add(follows if so else _NOTHING)
    known = {way: {verb: next(iter(f)) for verb, f in by.items() if len(f) == 1}
             for way, by in met.items()}
    shared = {}
    for way, by in known.items():
        every = set(by.values())
        if len(every) == 1 and len(by) >= _ENOUGH and None not in every:
            shared[way] = next(iter(every))
    return Lesson(known, shared)


def lesson() -> Lesson | None:
    raw = os.environ.get(ENV_LESSON, "").strip()
    path = Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "aftermath.txt"
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
def _learnt(path: Path, _changed: int) -> Lesson:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of

    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        story, after = line.split("|")
        so = not after.startswith("?")
        told = [read_thoughts(s, perspective="other") for s in sentences_of(story)]
        state = [replace(t, negated=True) if after.startswith("!") else t
                 for t in read_thoughts(after.lstrip("?! "), perspective="other")]
        if len(state) == 1 and _is_state(state[0]) and all(len(t) == 1 for t in told):
            cases.append(([t for (t,) in told], state[0], so))
    return learn(cases)


def lived_through(facts: tuple[ClauseThought, ...], alike=None) -> tuple[ClauseThought, ...]:
    """The facts, in the order told, each doing with what is so after it."""
    from debilgi.language.semantic_graph import proposition_key

    known = lesson()
    if known is None:
        return facts
    out: list[ClauseThought] = []
    for fact in facts:
        if _whereabouts(fact) and not fact.negated:  # what is told outweighs what followed
            out = [t for t in out if _whereabouts(t) != _whereabouts(fact)
                   or FOLLOWS not in t.evidence]
        out.append(fact)
        if (fact.clause_kind != "statement" or fact.negated or fact.predicate.lemma == "быть"
                or "guess" in fact.evidence or any(
                    d.role in {"condition", "unread"} for d in fact.dependencies)
                or (found := known.after(fact, alike)) is None):
            continue
        after, guess = found
        marks = (FOLLOWS, "rule:applied", *(("guess",) if guess else ()),
                 f"answer_on:{proposition_key(fact)!r}")
        if after.undoes:
            thing = _said_of(fact).get(after.undoes)
            stood = {}
            for t in out[:-1]:
                if thing and _whereabouts(t) == thing.head.lemma:
                    stood[proposition_key(replace(t, negated=False))] = t
            out += [replace(t, negated=True, evidence=marks) for t in stood.values()
                    if not t.negated]
        elif (state := _made(after, fact)) is not None:
            if not state.negated and (thing := _whereabouts(state)):
                out = [t for t in out if _whereabouts(t) != thing or t.negated]
            out.append(replace(state, evidence=marks, confidence=fact.confidence))
    return tuple(out)


def _whereabouts(thought: ClauseThought) -> str | None:
    """The thing a thought tells the place or the keeper of."""
    had = _said_of(thought)
    thing = had.get("subject")
    return thing.head.lemma if thing and _is_state(thought) and set(had) in (
        {"subject", "location"}, {"subject", "topic"}) else None


def _made(after: After, fact: ClauseThought) -> ClauseThought | None:
    had, places = _said_of(fact), []
    for place in after.places:
        if place.of is None:
            places.append(SemanticDependency(place.role, place.word))
            continue
        thing = had.get(place.of)
        if thing is None or thing.head.part_of_speech not in {"noun", "proper_noun", "pronoun"}:
            return None
        places.append(SemanticDependency(place.role, _put(thing, place)))
    return replace(after.like, dependencies=tuple(places), negated=after.negated,
                   source_event_id=fact.source_event_id)


def _put(thing: ConceptArgument, place: Place) -> ConceptArgument:
    """The thing in the form of the place it takes («в сад» → «в саду»)."""
    of = dict(thing.head.features)
    number = of.get("number") or "singular"
    case = place.case or "nominative"

    preposition = thing.preposition if place.preposition == "=" else place.preposition

    def form(word):
        said = DEFAULT_MORPHOLOGY.inflect(word.lemma, case=case, number=number)
        if case == "prepositional" and preposition in {"в", "во", "на"}:  # «в саду», not «в саде»
            other = DEFAULT_MORPHOLOGY.inflect(word.lemma, case="dative", number=number)
            if other and any("loc2" in r.grammemes and r.lemma == word.lemma
                             for r in DEFAULT_MORPHOLOGY.parse_word(other)):
                said = other
        return replace(word, surface=said or word.surface, features=tuple(sorted(
            {**dict(word.features), "case": case}.items())))

    return replace(
        thing, preposition=preposition, grammatical_case=case, head=form(thing.head),
        modifiers=tuple(form(m) if m.part_of_speech in {"adjective", "participle"} else m
                        for m in thing.modifiers))
