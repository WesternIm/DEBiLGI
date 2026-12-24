"""What holds of a kind, and what holds otherwise with a few of it (with ``own_word``).

«Все птицы летают» and «Пингвин не летает» do not undo each other, and neither is thrown in with
the other: the first is how it goes, the second is kept beside it, with whom or when it is so. Asked
of the kind, the agent says how it goes and then the nuance.

A word may also stand for two things: «Иногда волки это люди», «Наша группа называет себя волками».
That undoes nothing told of wolves either; but whoever is a wolf in that other sense is no beast by
it. Which sense it is, is told by the rest that is known of the one: a man who is a wolf is one of
those. No senses are listed here: another one is there only where it was told of.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

EVERY = frozenset({"весь", "каждый", "любой"})
_SOME = frozenset({"некоторый", "многие", "немногие", "отдельный", "редкий", "иной"})
_ASKS = frozenset({"кто", "что", "какой", "такой"})


def named(argument: ConceptArgument) -> tuple:
    """What stands in a place, whatever its number and case, and whether of all or not."""
    return (argument.head.lemma, tuple(sorted(
        m.lemma for m in argument.modifiers if m.lemma not in EVERY)),
        tuple(m.lemma for m in argument.postmodifiers))


def _parts(thought: ClauseThought) -> tuple[ConceptArgument | None, dict]:
    places = {d.role: d.argument for d in thought.dependencies}
    return places.pop("subject", None), places


def _told(thought: ClauseThought) -> tuple:
    _, places = _parts(thought)
    return thought.predicate.lemma, frozenset(
        (role, a.preposition or "", named(a)) for role, a in places.items() if role != "manner")


def of_a_kind(argument: ConceptArgument | None) -> bool:
    return argument is not None and argument.head.part_of_speech == "noun" and (
        dict(argument.head.features).get("number") == "plural"
        or any(m.lemma in EVERY for m in argument.modifiers))


def _is_a(thought: ClauseThought) -> tuple | None:
    """(who, what they are) of «Пингвин птица»."""
    who, places = _parts(thought)
    if who is None or thought.negated or thought.clause_kind != "statement" or (
            thought.predicate_class != "copular" or set(places) != {"predicate_complement"}
            or places["predicate_complement"].head.part_of_speech != "noun"):
        return None
    return named(who), named(places["predicate_complement"])


def those_of(kind: tuple, known: Iterable[ClauseThought]) -> set[tuple]:
    """Whoever was told to be of the kind, or of a kind that is of it."""
    links = [link for t in known if (link := _is_a(t)) is not None]
    found, new = set(), {kind}
    while new:
        new = {who for who, what in links if what in new} - found - {kind}
        found |= new
    return found


def otherwise(kind: tuple, said: ClauseThought, known: Iterable[ClauseThought]) -> list:
    """What was told of those of the kind that goes against ``said`` of the whole of it."""
    known = list(known)
    of_it, told = those_of(kind, known), _told(said)
    latest = {}
    for thought in known:
        who, _ = _parts(thought)
        if who is not None and thought.clause_kind == "statement" and (
                named(who) in of_it) and _told(thought) == told:
            latest[named(who)] = thought
    return [t for t in latest.values() if t.negated != said.negated]


def goes(question: ClauseThought, known: Iterable[ClauseThought]) -> tuple | None:
    """(how it goes with the kind asked of, what holds otherwise with some or at times), where
    both were told; the first as it is said beside the second, without «все»."""
    known = [t for t in known if t.clause_kind == "statement" and "guess" not in t.evidence]
    asked, places = _parts(question)
    if asked is None or question.focus_role not in {None, "predicate_complement"}:
        return None
    kind = named(asked)
    what_it_is = question.predicate_class == "copular" and {
        a.head.lemma for r, a in places.items()} <= _ASKS
    if question.focus_role is not None and not what_it_is or not (
            what_it_is or of_a_kind(asked)):
        return None
    general, partly = None, []
    for thought in known:
        who, its = _parts(thought)
        if who is None or not of_a_kind(who):
            continue
        some = any(m.lemma in _SOME for m in who.modifiers)
        if (who.head.lemma,) != kind[:1] or not some and named(who) != kind:
            continue
        if what_it_is:
            if (thought.predicate_class != "copular" or thought.negated
                    or "predicate_complement" not in its):
                continue
        elif _told(thought) != _told(question):
            continue
        if some or "manner" in its:
            partly.append(thought)
        else:
            general = thought
    if general is None:
        return None
    nuance = otherwise(kind, general, known) or [
        t for t in partly if _told(t) != _told(general) or t.negated != general.negated]
    if not nuance:
        return None
    return replace(general, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(m for m in d.argument.modifiers if m.lemma not in EVERY)))
        if d.role == "subject" else d for d in general.dependencies)), nuance


_CALL = frozenset({"называть", "звать"})  # «Они зовут себя волками»


def other_senses(kind: str, known: Iterable[ClauseThought]) -> tuple[set[str], bool]:
    """(what else those called so were told to be, whether someone goes by that name)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    others, a_name = set(), False
    for thought in known:
        who, its = _parts(thought)
        if who is None or thought.negated or thought.clause_kind not in {"statement", "content"}:
            continue
        what = its.get("predicate_complement")
        if (thought.predicate_class == "copular" and who.head.lemma == kind and what is not None
                and what.head.part_of_speech == "noun" and (
                    "manner" in its or any(m.lemma in _SOME for m in who.modifiers))):
            others.add(what.head.lemma)
        if thought.predicate.lemma in _CALL and (named_so := its.get("unread")) is not None:
            a_name |= any(r.lemma == kind and r.case == "instrumental" for w in (
                named_so.head.surface.split()) for r in DEFAULT_MORPHOLOGY.parse_word(w))
    return others, a_name


def in_another_sense(kind: str, kinds: Iterable[str], known: Iterable[ClauseThought]) -> bool:
    """Whether one told to be of ``kind``, and of the other ``kinds``, is so in the other sense of
    the word: they are what those are, or are nothing the first sense goes with."""
    known, kinds = list(known), {k for k in kinds if k != kind}
    others, a_name = other_senses(kind, known) if kinds else ((), False)
    if not others and not a_name:
        return False
    up: dict = {}
    for thought in known:
        if (link := _is_a(thought)) is not None and "manner" not in _parts(thought)[1] and not any(
                m.lemma in _SOME for m in _parts(thought)[0].modifiers):
            up.setdefault(link[0][0], set()).add(link[1][0])

    def above(words: set[str]) -> set[str]:
        found, new = set(), set(words)
        while new:
            found |= new
            new = {up_ for w in new for up_ in up.get(w, ())} - found
        return found

    own = above({kind})
    return any(above({k}) & others or a_name and k not in own and kind not in above({k})
               for k in kinds)


def said_shortly(nuance: list[ClauseThought]) -> ClauseThought:
    """«Пингвин и страус не летают»: a few told of as one."""
    from debilgi.language.joined import together

    return (together(nuance[:5], "subject") if nuance[1:] else None) or nuance[-1]
