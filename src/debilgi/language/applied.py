"""What was told of a kind, or under a condition, taken to one case (``DEBILGI_THOUGHT_APPLY``).

«Рыбы дышат жабрами» and «Карп это рыба» give «Карп дышит жабрами»; «если сумма больше 1000
рублей, счёт подписывает директор» and «Сумма 5000 рублей» give «Счёт подписывает директор».

Of kinds: what was told of the one itself stands before what was told of its kind, and the nearer
kind before the farther one («Птицы летают», «Пингвины не летают»). A kind told of whole («все»,
«каждый») gives what is so; a kind only named («Собаки лают») has its exceptions, so it gives a
guess. What some of a kind did once («Собаки съели котлету») or do right now says nothing of the
kind.

Of conditions: what hangs on a condition holds when every part of the condition does, by what was
told or by what follows from it. A condition not met, or not known to be, gives nothing: it does
not say the thing is not so.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme

APPLIED = "applied"
_EVERY = frozenset({"весь", "каждый", "любой", "всякий"})  # the words that name a kind whole
_NOW = frozenset({"сейчас", "теперь", "уже", "ещё", "пока", "сегодня", "опять", "снова"})
_ROUNDS = 3  # a condition may hang on what another one gave


def _role(thought: ClauseThought, role: str) -> ConceptArgument | None:
    return next((d.argument for d in thought.dependencies if d.role == role), None)


def _present(thought: ClauseThought) -> bool:
    features = dict(thought.predicate.features)
    return features.get("tense", "present") == "present" and (
        features.get("aspect") != "perfective")


def _one(argument: ConceptArgument) -> tuple:
    """Which thing an argument names: the word, what it is like and whose it is."""
    return (argument.head.lemma, tuple(sorted(m.lemma for m in argument.modifiers)),
            tuple(m.lemma for m in argument.postmodifiers))


def is_a(fact: ClauseThought) -> tuple[ConceptArgument, str] | None:
    """(one, its kind) of «Карп это рыба», «Асель врач»."""
    one, kind = _role(fact, "subject"), _role(fact, "predicate_complement")
    if (one is None or kind is None or fact.clause_kind != "statement"
            or fact.predicate_class != "copular" or not _present(fact)
            or len(fact.dependencies) != 2 or kind.preposition or kind.postmodifiers
            or kind.head.part_of_speech != "noun" or one.head.part_of_speech != "noun"
            or "indeclinable" in dict(kind.head.features)
            or any(m.part_of_speech == "number" or m.lemma in _EVERY
                   for a in (one, kind) for m in a.modifiers)):
        return None
    return one, kind.head.lemma


def _of_kind(fact: ClauseThought, conditional: bool = False) -> tuple[str, bool] | None:
    """(the kind, told of all of it) of «Рыбы дышат жабрами», «Каждый студент сдаёт экзамен»."""
    kind = _role(fact, "subject")
    if (kind is None or kind.preposition or kind.postmodifiers or not _present(fact)
            or kind.head.part_of_speech != "noun" or kind.head.entity_kind == "name"
            or any(d.role in {"time", "unread"} for d in fact.dependencies)
            or any(w.lemma in _NOW for d in fact.dependencies
                   for w in (d.argument.head, *d.argument.modifiers))):
        return None
    every = len(kind.modifiers) == 1 and kind.modifiers[0].lemma in _EVERY
    if kind.modifiers and not every:
        return None  # «эти собаки», «наши кошки»: some of them
    many = dict(kind.head.features).get("number") == "plural"
    return (kind.head.lemma, every) if every or many or conditional else None


def _instead(argument: ConceptArgument, kind: str, one: ConceptArgument) -> ConceptArgument:
    """``one`` where the kind stood: as the thing itself or as whose it is («плотность тела»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def named(word: ConceptLexeme) -> ConceptLexeme:
        case = dict(word.features).get("case") or argument.grammatical_case
        features = {**dict(one.head.features), **({"case": case} if case else {})}
        said = one.head.surface if case in {None, "nominative"} else DEFAULT_MORPHOLOGY.inflect(
            one.head.lemma, case=case, number=features.get("number"))
        return replace(one.head, surface=said or one.head.surface,
                       features=tuple(features.items()))

    if argument.head.lemma == kind and all(m.lemma in _EVERY for m in argument.modifiers):
        return replace(argument, head=named(argument.head), modifiers=one.modifiers,
                       postmodifiers=one.postmodifiers)
    return replace(argument, postmodifiers=tuple(
        named(m) if m.lemma == kind else m for m in argument.postmodifiers))


def _said_of(fact: ClauseThought, kind: str, one: ConceptArgument) -> ClauseThought:
    """What was told of the kind, said of the one; the doing agrees with it anew."""
    features = tuple((k, one_of) for k, one_of in fact.predicate.features
                     if k not in {"number", "gender"})
    predicate = fact.predicate if fact.predicate_class == "copular" else replace(
        fact.predicate, features=features, surface=fact.predicate.lemma)
    return replace(fact, predicate=predicate, dependencies=tuple(
        replace(d, argument=_instead(d.argument, kind, one)) for d in fact.dependencies))


@lru_cache(maxsize=2048)
def _parts_of(condition: str) -> tuple[ClauseThought, ...]:
    """What a condition says, part by part, or ``()`` when any of it is not understood."""
    from debilgi.language.semantic_graph import read_thoughts

    _, _, said = condition.partition(" ")  # the word that opens it («если», «когда»)
    words = said.casefold().split()
    if not said or "или" in words or "бы" in words:
        return ()
    parts = tuple(t for t in read_thoughts(said[:1].upper() + said[1:] + ".",
                                           perspective="other") if t.clause_kind == "statement")
    if any(d.role in {"unread", "condition"} for t in parts for d in t.dependencies) or (
            len(parts) <= words.count("и")) or "guess" in {e for t in parts for e in t.evidence}:
        return ()
    return parts


def _based_on(facts, *marks: str) -> tuple[str, ...]:
    from debilgi.language.semantic_graph import proposition_key

    return tuple(dict.fromkeys((f"rule:{APPLIED}", *marks, *(
        e for f in facts for e in (
            [e for e in f.evidence if e.startswith("answer_on:")]
            if any(m.startswith("rule:") for m in f.evidence)
            else [f"answer_on:{proposition_key(f)!r}"])))))


def _holds(part: ClauseThought, facts):
    """(the records it rests on, whether that is a guess) when a part of a condition is so."""
    from debilgi.language.semantic_graph import _moves_on_records, proposition_key

    asked = replace(part, clause_kind="question", focus_role=None, negated=False, evidence=())
    for kind, thought in _moves_on_records(asked, facts, single=frozenset(), applying=True):
        if kind in {"answer", "guess"}:
            if thought.negated != part.negated or "correction" in thought.evidence or (
                    _role(thought, "condition") is not None):
                return None
            keys = {e for e in thought.evidence if e.startswith("answer_on:")}
            used = tuple(f for f in facts if f"answer_on:{proposition_key(f)!r}" in keys)
            return (used, kind == "guess") if used else None
    return None


def applied(question: ClauseThought, told: tuple[ClauseThought, ...]) -> tuple:
    """What follows of single things from what was told of kinds and under conditions, as far as
    it may bear on ``question``; ``told`` holds the facts and what was said only under a
    condition, in the order they were told."""
    from debilgi.language.held_thoughts import asserted
    from debilgi.language.semantic_graph import conditional, proposition_key

    facts = asserted(told)
    under, doings = [], {question.predicate.lemma}
    rest = [(t, _parts_of(_role(t, "condition").head.surface)) for t in told
            if conditional(t) and t.clause_kind == "content"]
    for _ in range(_ROUNDS):  # what is asked, and what that hangs on in its turn
        near = [(t, parts) for t, parts in rest if parts and t.predicate.lemma in doings]
        under += near
        rest = [item for item in rest if item not in near]
        doings |= {p.predicate.lemma for _, parts in near for p in parts}
    known = {proposition_key(f, signed=False) for f in facts}
    made: list[ClauseThought] = []

    def add(thought: ClauseThought) -> bool:
        key = proposition_key(thought, signed=False)
        if key in known:
            return False  # told of it itself, or given by a nearer kind
        known.add(key)
        made.append(thought)
        return True

    links: dict = {}  # which one → (itself, [(kind, the record)])
    for fact in facts:
        if not fact.negated and (link := is_a(fact)) is not None and link[0].head.lemma != link[1]:
            links.setdefault(_one(link[0]), (link[0], []))[1].append((link[1], fact))
    lines = []  # (one, kind, the records that say so), nearer kinds first
    for one, kinds in links.values():
        seen, frontier = {one.head.lemma}, [(k, (f,)) for k, f in kinds]
        while frontier:
            following = []
            for kind, why in frontier:
                if kind in seen:
                    continue
                seen.add(kind)
                lines.append((one, kind, why))
                following += [(k, (*why, f)) for k, f in links.get((kind, (), ()), (None, ()))[1]]
            frontier = following
    general: dict = {}  # kind → what was told of it, the later word first
    for fact in reversed(facts) if lines else ():
        if fact.clause_kind == "statement" and fact.predicate.lemma in doings and (
                of := _of_kind(fact)) is not None and is_a(fact) is None:
            general.setdefault(of[0], []).append((fact, of[1]))
    for one, kind, why in lines:
        for fact, every in general.get(kind, ()):
            used = (*why, fact)
            guess = not every or any("guess" in f.evidence for f in used)
            add(replace(_said_of(fact, kind, one), evidence=_based_on(
                used, *(("guess",) if guess else ())), confidence=round(
                    min(f.confidence for f in used) * (0.5 if guess else 0.8), 3)))

    cases = []  # (what holds under it, the condition's parts, the records behind, a guess)
    for thought, parts in under:
        bare = replace(thought, clause_kind="statement", dependencies=tuple(
            d for d in thought.dependencies if d.role != "condition"))
        cases.append((bare, parts, (thought,), "guess" in thought.evidence))
        of = _of_kind(bare, conditional=True)
        for one, kind, why in lines if of else ():
            if kind == of[0]:
                cases.append((_said_of(bare, kind, one), tuple(
                    _said_of(p, kind, one) for p in parts), (*why, thought), True))
    for _ in range(_ROUNDS if cases else 0):
        grew = False
        for bare, parts, why, guess in cases:
            if proposition_key(bare, signed=False) in known:
                continue
            held = [_holds(p, (*facts, *made)) for p in parts]
            if any(h is None for h in held):
                continue
            used = tuple(dict.fromkeys((*why, *(f for records, _ in held for f in records))))
            guess = guess or any(g for _, g in held) or any("guess" in f.evidence for f in used)
            grew |= add(replace(bare, evidence=_based_on(
                used, *(("guess",) if guess else ())), confidence=round(
                    min(f.confidence for f in used) * (0.5 if guess else 0.8), 3)))
        if not grew:
            break
    return tuple(made)
