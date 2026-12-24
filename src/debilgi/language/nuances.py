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
from contextvars import ContextVar
from dataclasses import replace

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

# How close words are by the talk they were heard in (``distributional``), where that was learned.
NEAR: ContextVar = ContextVar("near", default=None)
_BY_CHANCE = 0.03     # so rarely may words of no matter what lean as far to one of the senses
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
    both were told; the first as it is said beside the second, without «все». Asked what a
    kind is, that is given even where there is no nuance to it."""
    known = [t for t in known if t.clause_kind == "statement" and "guess" not in t.evidence]
    asked, places = _parts(question)
    if question.focus_role == "subject" and question.predicate_class != "copular":
        return _who(question, known)
    if asked is None or question.focus_role not in {None, "predicate_complement"}:
        return None
    kind = named(asked)
    what_it_is = question.predicate_class == "copular" and {
        a.head.lemma for r, a in places.items()} <= _ASKS
    if question.focus_role is not None and not what_it_is or not (
            what_it_is or of_a_kind(asked)):
        return None
    general, partly, a_noun = None, [], None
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
            if what_it_is and its["predicate_complement"].head.part_of_speech == "noun":
                a_noun = thought
    if general is None:
        return None
    nuance = otherwise(kind, general, known) or [
        t for t in partly if _told(t) != _told(general) or t.negated != general.negated]
    if not nuance and what_it_is:
        nuance = [t for t in known if _goes_by(t, kind[0])][-1:]  # another thing called so
    if not nuance:  # («Кто такие тигры?») what they are, and not who is one of them
        return (a_noun, []) if a_noun is not None and any(
            m.lemma == "такой" for a in places.values() for m in a.postmodifiers) else None
    return _not_of_all(general), nuance


def _not_of_all(general: ClauseThought) -> ClauseThought:
    return replace(general, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(m for m in d.argument.modifiers if m.lemma not in EVERY)))
        if d.role == "subject" else d for d in general.dependencies))


def _who(question: ClauseThought, known: list[ClauseThought]) -> tuple | None:
    """«Кто курит?», where a kind does but for some of it."""
    told = [t for t in known if _told(t) == _told(question) and _parts(t)[0] is not None
            and t.negated == question.negated]
    kinds = [t for t in told if of_a_kind(_parts(t)[0]) and not any(
        m.lemma in _SOME for m in _parts(t)[0].modifiers)]
    if len({named(_parts(t)[0]) for t in kinds}) != 1:
        return None
    from debilgi.language.joined import together

    kind = named(_parts(kinds[-1])[0])
    nuance = otherwise(kind, kinds[-1], known)
    if not nuance:
        return None
    of_it = those_of(kind, known)
    besides = {named(_parts(t)[0]): t for t in told if named(_parts(t)[0]) not in of_it | {kind}}
    general = _not_of_all(kinds[-1])
    if besides:
        general = together([general, *besides.values()], "subject")
    return (general, nuance) if general is not None else None


_CALL = frozenset({"называть", "звать"})  # «Они зовут себя волками»


def _goes_by(thought: ClauseThought, kind: str) -> bool:
    """«Наша группа называет себя волками»"""
    called = _parts(thought)[1].get("instrumental")
    return thought.predicate.lemma in _CALL and called is not None and called.head.lemma == kind


def other_senses(kind: str, known: Iterable[ClauseThought]) -> tuple[set[str], bool]:
    """(what else those called so were told to be, whether someone goes by that name)."""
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
        a_name |= _goes_by(thought, kind)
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


def _words(thoughts: Iterable[ClauseThought], but: Iterable[str] = ()) -> set[str]:
    """What is spoken of in them, names and small words aside. Of a doing with something in it,
    that something: to live is nothing of its own, to live in a wood is."""
    found = set()
    for thought in thoughts:
        if thought.predicate_class == "lexical" and all(
                d.role in {"subject", "manner"} for d in thought.dependencies):
            found.add(thought.predicate.lemma)
        for d in thought.dependencies:
            for m in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers):
                if m.part_of_speech in {"noun", "adjective", "verb"} and not (
                        dict(m.features).get("proper")):
                    found.add(m.lemma)
    return found - set(but) - EVERY - _SOME


def ties(kind: str, known: Iterable[ClauseThought]) -> tuple[set[str], set[str]]:
    """The words that go with either sense of ``kind``: what was told of it and of what it is, and
    what was told of the others called so."""
    known = [t for t in known if "guess" not in t.evidence]
    others, _ = other_senses(kind, known)
    calls = [t for t in known if _goes_by(t, kind)]
    second = others | {_parts(t)[0].head.lemma for t in calls}
    first, new = set(), {kind}
    while new:
        first |= new
        new = {_is_a(t)[1][0] for t in known if _is_a(t) is not None and of_a_kind(_parts(t)[0])
               and _is_a(t)[0][0] in new and "manner" not in _parts(t)[1]} - first - second

    these, those = set(first), set(second)
    for thought in known:  # those known to be of either tell what goes with it, too
        who, its = _parts(thought)
        if who is None or thought.negated or of_a_kind(who):
            continue
        heads = {(bool(a.preposition), a.head.lemma) for a in its.values()}
        if any(lemma in second and (put or lemma in others) for put, lemma in heads):
            those.add(who.head.lemma)
        elif any(not put and lemma in first - {kind} for put, lemma in heads):
            these.add(who.head.lemma)

    def told_of(some):
        return [t for t in known if _parts(t)[0] is not None and t not in calls and (
            _parts(t)[0].head.lemma in some)]

    return (first | _words(told_of(these))) - {kind, *_CALL} - second, (
        second | _words(told_of(those))) - {kind, *_CALL} - first


def leans(words: Iterable[str], first: set[str], second: set[str]) -> int:
    """1 where ``words`` go with the first, 2 with the second, 0 where that cannot be told: words
    taken by chance would lean as far too often."""
    import numpy as np

    words, near = set(words), NEAR.get()
    said = len(words & first) - len(words & second)
    if said or near is None:
        return 1 if said > 0 else 2 if said < 0 else 0

    def of(these):
        rows = [v for w in sorted(these) if (v := near.vector(w)) is not None]
        middle = np.sum(rows, 0) if rows else np.zeros(1)
        size = np.linalg.norm(middle)
        return near.vectors @ (middle / size) if size else None

    one, other = of(first), of(second)
    at = [near.index[w] for w in sorted(words) if w in near.index]
    if one is None or other is None or not at:
        return 0
    lean = one - other
    lean = lean - lean.mean()        # one of the two may be nearer to everything
    if not (usual := np.sqrt((lean * lean).mean())):
        return 0
    far = lean[at].sum() / (usual * np.sqrt(len(at)))
    if (np.sign(far) * lean / usual >= abs(far)).mean() > _BY_CHANCE:
        return 0
    return 1 if far > 0 else 2


FIRST, SECOND = 1, 2
UNSURE = "sense_open:"  # the mark of what follows of one who may be so in another sense


def sense_of(one: ConceptArgument, kind: str, kinds: Iterable[str],
             known: Iterable[ClauseThought]) -> tuple[int, bool]:
    """In which sense ``one`` is told to be of ``kind``, 0 where nothing tells, and whether that
    was told and not only made out by what else is spoken of with them."""
    known, kinds = list(known), list(kinds)
    others, a_name = other_senses(kind, known)
    if not others and not a_name:
        return FIRST, True
    whose = [t for t in known if "guess" not in t.evidence and _parts(t)[0] is not None
             and named(_parts(t)[0]) == named(one)]
    groups = {_parts(t)[0].head.lemma for t in known if _goes_by(t, kind)}
    for thought in reversed(whose):  # («Рекс из нашей группы», «Рекс не человек»)
        if any(a.head.lemma in groups | others and (a.preposition or a.head.lemma in others)
               for a in _parts(thought)[1].values()) and thought.clause_kind == "statement":
            return (FIRST if thought.negated else SECOND), True
    if in_another_sense(kind, kinds, known):
        return SECOND, True
    first, second = ties(kind, known)
    if any(k in first for k in kinds if k != kind):
        return FIRST, True
    return leans(_words(whose, (kind,)), first, second), False


def what_would_tell(one: ConceptArgument, kind: str,
                    known: Iterable[ClauseThought]) -> ClauseThought | None:
    """«Рекс из вашей группы?», «Дима человек?»: what to ask to know in which sense they are."""
    known = list(known)
    call = next((t for t in reversed(known) if _goes_by(t, kind)), None)
    others, _ = other_senses(kind, known)
    is_so = next((t for t in reversed(known) if _is_a(t) is not None), None)
    if is_so is None or call is None and not others:
        return None
    if call is not None:
        group = _parts(call)[0]
        place = replace(is_so.dependencies[-1], role="topic", argument=replace(
            group, head=_of_which(group.head), preposition="из", grammatical_case="genitive",
            modifiers=tuple(_of_which(replace(m, lemma=_YOURS.get(m.lemma, m.lemma)))
                            for m in group.modifiers)))
    else:
        place = next(d for t in known for d in t.dependencies
                     if d.role == "predicate_complement" and d.argument.head.lemma in others)
        place = replace(place, argument=replace(place.argument, head=replace(
            _of_which(place.argument.head, "nominative"), features=tuple(
                (name, dict(one.head.features).get("number", value) if name == "number" else value)
                for name, value in place.argument.head.features))))
    return replace(is_so, clause_kind="question", focus_role=None, evidence=(), negated=False,
                   response_polarity=None, dependencies=(replace(
                       is_so.dependencies[0], role="subject", argument=one), place))


def of_the_others(question: ClauseThought,
                  known: Iterable[ClauseThought]) -> list[ClauseThought]:
    """The question put of the others called so: «Волки играют в футбол?» of «наша группа», who
    call themselves wolves. Not the other way round: what was told of wolves may be of beasts."""
    known = list(known)
    one, _ = _parts(question)
    if one is None or question.focus_role == "subject":
        return []
    found = []
    for call in known:
        called = _parts(call)[1].get("instrumental")
        if called is None or not _goes_by(call, called.head.lemma):
            continue
        if one.head.lemma == called.head.lemma and not one.postmodifiers:
            found.append(replace(question, dependencies=tuple(
                replace(d, argument=_parts(call)[0]) if d.role == "subject" else d
                for d in question.dependencies)))
    return found


def senses(question: ClauseThought, known: Iterable[ClauseThought]) -> list[ClauseThought]:
    """All that a word was told to be: «Что такое коса?» of the hair and of the tool, «Волки
    люди?» of the beasts and of the team called so. Nothing where one sense answers."""
    known = list(known)
    one, its = _parts(question)
    what = its.get("predicate_complement")
    if one is None or what is None or set(its) != {"predicate_complement"} or question.negated or (
            question.predicate_class != "copular" or one.postmodifiers
            or one.head.part_of_speech != "noun"):
        return []
    told: dict = {}
    for thought in known:
        if (link := _is_a(thought)) is not None and link[0][0] == one.head.lemma and not (
                link[0][2] or any(m.lemma in _SOME for m in _parts(thought)[0].modifiers)):
            told[link[1]] = thought
    told = {of: replace(t, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(m for m in d.argument.modifiers if m.lemma not in EVERY)))
        for d in t.dependencies)) for of, t in told.items()}  # («Волки звери»)
    if any(m.lemma == "такой" for m in what.postmodifiers):
        return list(told.values()) if len(told) > 1 else []
    called = [as_yours(t) for t in known if _goes_by(t, one.head.lemma)]
    if question.focus_role is not None or what.head.part_of_speech != "noun" or not told or (
            what.head.lemma in {of[0] for of in told}):
        return []
    return [*told.values(), *called] if called else []


def made_out(question: ClauseThought, known: Iterable[ClauseThought]) -> tuple | None:
    """Asked whether one is what the first sense of a word goes with: that they are of the others
    called so, where what else is told of them goes with those; and the records behind it."""
    known = list(known)
    one, its = _parts(question)
    if one is None or question.focus_role is not None or question.predicate_class != "copular" or (
            "predicate_complement" not in its):
        return None
    whose = [t for t in known if _parts(t)[0] is not None and named(_parts(t)[0]) == named(one)]
    kinds = [_is_a(t)[1][0] for t in whose if _is_a(t) is not None]
    for kind in kinds:
        if sense_of(one, kind, kinds, known) == (SECOND, False) and its[
                "predicate_complement"].head.lemma in ties(kind, known)[0] and (
                of_them := what_would_tell(one, kind, known)) is not None:
            return replace(of_them, clause_kind="statement"), [
                *whose, *(t for t in known if _goes_by(t, kind))]
    return None


def rather(correction: ClauseThought, known: Iterable[ClauseThought]) -> ClauseThought | None:
    """What says it better than «Дима волк», asked if he is a beast, where he is a wolf in the
    other sense: «Дима из вашей группы», «Дима человек»."""
    known = list(known)
    one, its = _parts(correction)
    if one is None or "predicate_complement" not in its or correction.negated:
        return None
    kind = its["predicate_complement"].head.lemma
    whose = [t for t in known if t.predicate_class == "copular" and t.clause_kind == "statement"
             and not t.negated and _parts(t)[0] is not None and named(_parts(t)[0]) == named(one)]
    kinds = [_is_a(t)[1][0] for t in whose if _is_a(t) is not None]
    if sense_of(one, kind, kinds, known) != (SECOND, True):
        return None
    groups = {_parts(t)[0].head.lemma for t in known if _goes_by(t, kind)}
    told = [t for t in whose if _is_a(t) is not None and _is_a(t)[1][0] != kind or any(
        a.preposition and a.head.lemma in groups for a in _parts(t)[1].values())]
    return as_yours(told[-1]) if told else None


def as_yours(thought: ClauseThought) -> ClauseThought:
    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(_of_which(replace(m, lemma=_YOURS[m.lemma]), dict(
            m.features).get("case", "nominative")) if m.lemma in _YOURS else m
            for m in d.argument.modifiers))) for d in thought.dependencies))


_YOURS = {"наш": "ваш"}


def as_theirs(thought: ClauseThought) -> ClauseThought:
    """«Рекс из вашей группы» as they would tell it: «из нашей»."""
    back = {v: k for k, v in _YOURS.items()}
    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(replace(m, lemma=back.get(m.lemma, m.lemma), surface=back.get(
            m.lemma, m.surface)) for m in d.argument.modifiers))) for d in thought.dependencies))


def _of_which(word, case="genitive"):
    """The word by its plain form, for the saying to put it in the case it needs."""
    return replace(word, surface=word.lemma, features=tuple(
        (name, case if name == "case" else value) for name, value in word.features))


def said_shortly(nuance: list[ClauseThought]) -> ClauseThought:
    """«Пингвин и страус не летают»: a few told of as one."""
    from debilgi.language.joined import together

    return (together(nuance[:5], "subject") if nuance[1:] else None) or nuance[-1]
