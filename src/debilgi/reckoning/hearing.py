"""From what the mind read in a line to the amounts told in it (``stories.Told``).

Only the shape of a thought is looked at: which of its things is counted and who else takes part.
What a doing means for the heaps is not here; that is learnt."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace

from debilgi.language.joined import BESIDE
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme
from debilgi.reckoning.stories import _ASKED, Told

_COUNTED_PLACES = ("direct_object", "subject", "predicate_complement", "topic", "manner")
_WHO_PLACES = frozenset({"subject", "indirect_object", "topic", "location"})
# they say how much of a thing or point at it, not which sort it is of
_NO_KIND = frozenset({"один", "весь", "каждый", "этот", "тот", "свой", "сам", "сколько"})
MEASURE = "measure"  # «на 6 бусин больше»: what the amount is told beside


def number_words(count: Iterable[str]) -> dict[str, int]:
    """The words a child counts by, in order: each is as many as were said up to it."""
    return {word: n for n, word in enumerate(count, 1)}


def _many(argument: ConceptArgument, numbers: Mapping[str, int]) -> tuple[int | str | None, bool]:
    """(how many, whether anything is said of it)"""
    words = (*argument.modifiers, *argument.postmodifiers)
    if sum(w.surface.isdigit() or _number(w.surface, numbers) is not None for w in words) > 1:
        return None, True  # («двадцать пять»: how two words go together is not known)
    for word in words:
        if word.surface.isdigit():
            return int(word.surface), True
        if word.lemma == "сколько":
            return _ASKED, True
        if (n := _number(word.surface, numbers)) is not None:
            return n, True
    if argument.head.lemma == "сколько":
        return _ASKED, True
    if argument.head.part_of_speech == "number":  # («нашла ещё 2»)
        said = argument.head.surface
        return (int(said) if said.isdigit() else _number(said, numbers)), True
    return None, False


def _number(word: str, numbers: Mapping[str, int]) -> int | None:
    """The number a word of the rhyme is in any of its forms («две» is «два»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    word = word.casefold()
    said = {numbers[r.lemma] for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.lemma in numbers}
    return numbers.get(word, said.pop() if len(said) == 1 else None)


def _may_be(argument: ConceptArgument) -> frozenset[str]:
    """All the things a counted word may name: «шаров» is of a «шар», «кур» of a «курица»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return frozenset(r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(
        argument.head.surface.casefold()) if r.part_of_speech == "noun") | {argument.head.lemma}


def _same_thing(thing: str, may_be: frozenset[str], known: dict[str, frozenset[str]]) -> str:
    """The thing of the story that a word names, when it can be no other; else a new one."""
    if thing in known:
        known[thing] |= may_be
        return thing
    met = [k for k, names in known.items() if names & may_be]
    if len(met) == 1:
        known[met[0]] &= may_be
        return met[0]
    known[thing] = may_be
    return thing


def _kind(argument: ConceptArgument) -> tuple[str, ...]:
    """Which of its things is meant: «красные» яблоки, литры «воды», пачка «чая»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def named(word: str) -> str | None:
        return next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)
                     if r.part_of_speech in {"adjective", "participle", "noun"}), None)

    return tuple(sorted(
        kind for w in (*argument.modifiers, *argument.postmodifiers)
        if w.part_of_speech != "number" and w.surface.isalpha()
        and (kind := named(w.surface.casefold())) is not None and kind not in _NO_KIND))


def _of_kinds(told: list[Told], kinds: dict[tuple[int, str], tuple[str, ...]]) -> list[Told]:
    """The story with its kinds held apart, where one thing is told of in more than one: litres of
    milk are not added to litres of water. ``kinds``: by the doing and the word."""
    many: dict[str, set[tuple[str, ...]]] = {}
    for (_, word), kind in kinds.items():
        many.setdefault(word, set()).add(kind)
    apart = {word for word, of in many.items() if len(of - {()}) > 1}
    if any(kind == () and word in apart and not told[-1].asks or (
            kind == () and word in apart and doing != told[-1].doing)
           for (doing, word), kind in kinds.items()):
        return []  # (so many packets, where tea and salt were told of): of which, is not known

    def named(doing: int, word: str | None) -> str | None:
        return " ".join((word, *kinds[doing, word])) if word in apart and (
            doing, word) in kinds else word

    return [replace(t, thing=named(t.doing, t.thing), holders=tuple(
        (place, named(t.doing, who)) for place, who in t.holders)) for t in told]


def _per(when: str) -> str | None:
    """«4 километра в час»: the thing one of which the amount is told of."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = when.split()
    return next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(words[1])
                 if r.part_of_speech == "noun" and r.case == "accusative"), None) if (
                     len(words) == 2 and words[0] == "в") else None


def _as_counted(dependency) -> tuple[str, ConceptArgument]:
    """«за 300 рублей», kept word for word, is so many of a thing after a preposition."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.structured_utterance import _complement_role

    role, argument = dependency.role, dependency.argument
    if role != "unread" or not (said := re.fullmatch(
            r"([^\W\d_]+) (\d+) ([^\W\d_]+)", argument.head.surface)):
        return role, argument
    word = said[3].casefold()
    thing = next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)
                  if r.part_of_speech == "noun" and r.is_known), word)
    where = "location" if _complement_role(said[1].casefold()).startswith("location") else "topic"
    return where, ConceptArgument(
        ConceptLexeme(thing, word, "noun"), (ConceptLexeme(said[2], said[2], "number"),),
        preposition=said[1].casefold())


def told_of(thought: ClauseThought, numbers: Mapping[str, int]) -> Told | None:
    """The amount a thought tells of or asks for, the first where it tells several."""
    return next(iter(tells(thought, numbers)), None)


def tells(thought: ClauseThought, numbers: Mapping[str, int]) -> tuple[Told, ...]:
    """Every amount a thought tells of or asks for: «раздал 20 мячей 5 командам» tells two."""
    measure = next((d.argument.head.lemma for d in thought.dependencies
                    if d.role == MEASURE), None)
    places = [(role, a) for role, a in map(_as_counted, thought.dependencies)
              if role not in {MEASURE, "comparison"}]
    counted = [(role, a, many) for role, a in places
               for many, said in [_many(a, numbers)] if said]
    each = None
    if len(counted) > 1 and (one := next((c for c in counted if c[2] == 1), None)):
        each, counted = one[1].head.lemma, [c for c in counted if c is not one]
    if len(counted) == 1 and counted[0][2] == _ASKED and each is None and sum(
            m.lemma == "сколько" or _number(m.surface, numbers) is not None or m.surface.isdigit()
            for m in counted[0][1].modifiers) > 1:
        # («Сколько стоит один билет?»: it is not asked how many tickets)
        role, thing, _ = counted[0]
        said = _many(replace(thing, modifiers=tuple(
            m for m in thing.modifiers if m.lemma != "сколько")), numbers)[0]
        if said != 1:
            return ()
        each, counted = thing.head.lemma, [("manner", ConceptArgument(
            ConceptLexeme("сколько", "сколько", "adverb")), _ASKED)]
    if not counted:
        # «Петя отдал яблоки»: some of them
        some = [(r, a) for r, a in places if r == "direct_object" and not a.preposition]
        if len(some) != 1 or thought.clause_kind == "question":
            return ()
        counted = [(*some[0], None)]
    counted.sort(key=lambda c: (c[1].preposition is not None, c[0] == "indirect_object"))
    verb = thought.predicate.lemma
    if thought.predicate_class == "copular" or verb == "быть":
        verb = "быть " + (thought.semantic_time.tense or dict(thought.predicate.features).get(
            "tense") or "present")
    per = next((unit for r, a in places if r == "time" and (unit := _per(a.head.surface))), None)
    # («Сколько рублей стоят 3 билета?» asks of the one amount and tells the other)
    asked_of = any(c[2] == _ASKED for c in counted)
    counted.sort(key=lambda c: c[2] == _ASKED)
    than = next((d.argument.head.lemma for d in thought.dependencies
                 if measure and d.role == "comparison"), None)
    found = []
    for role, thing, many in counted:
        # «отдал Оле 2»: a bare number stands by whoever it was said after
        bare = any(w.part_of_speech == "mark" and w.surface.isdigit() for w in thing.postmodifiers
                   ) or thing.head.part_of_speech in {"pronoun", "number"}  # («8 он отдал Лёше»)
        own = thing.head.lemma not in {"сколько"} and not bare
        who = tuple(sorted(
            (f"{r} {a.preposition or ''}".strip(), a.head.lemma) for r, a in (
                (role.removeprefix(BESIDE), a) for role, a in places)
            if r in _WHO_PLACES and (a is thing and bare or all(a is not c[1] for c in counted))
            and a.head.lemma != each))
        found.append(Told(
            verb, who, thing.head.lemma if own else None, many,
            "" if bare or role == "manner" else f"{role} {thing.preposition or ''}".strip(),
            per, each, thought.clause_kind == "question" and (many == _ASKED or not asked_of),
            measure, than,
            dict(thought.predicate.features).get("aspect") == "imperfective"))
    return tuple(found)


def heard(thoughts: Iterable[ClauseThought], numbers: Mapping[str, int]) -> list[Told]:
    """What a story tells, in the order told: «он» is whoever was named last, «отдал Оле 2» is
    of what was counted last."""
    told: list[Told] = []
    thing, before_it = None, []
    knows: dict[str, frozenset[str]] = {}
    known: dict[str, frozenset[str]] = {}
    kinds: dict[tuple[int, str], tuple[str, ...]] = {}
    for doing, thought, one in (
            (i, t, one) for i, t in enumerate(thoughts) for one in tells(t, numbers)):
        one = replace(one, doing=doing)
        said = next((d.argument for d in thought.dependencies
                     if d.argument.head.lemma == one.thing), None)
        if said is not None:
            one = replace(one, thing=_same_thing(one.thing, _may_be(said), known))
            kinds[doing, one.thing] = _kind(said)
        before = told[-1] if told else None
        if one.asks and before is not None and before.asks and replace(
                one, holders=before.holders, doing=before.doing) == before:
            # «Сколько у Пети и Оли?»: the mind asks it of each, and it is asked of both
            told[-1] = replace(before, holders=(*before.holders, *one.holders))
            continue
        people = {d.argument.head.lemma: d.argument for d in thought.dependencies
                  if d.role in _WHO_PLACES}
        named = {}
        for _, h in one.holders:
            if h not in _INSTEAD and h in people:
                named[h] = _same_thing(h, _may_be(people[h]), knows)
                kinds[doing, named[h]] = _kind(people[h])
        if one.asks and one.thing is None and not one.holders:
            # («Сколько стоят 3 билета?»: of what such a doing was told in)
            here = {t.thing for t in told if t.doing == doing}
            one = replace(one, thing=next((t.thing for t in reversed(told) if t.verb == one.verb
                                           and t.doing != doing and t.thing not in here), None))
            if one.thing is None:
                return []
        one = replace(one, thing=one.thing or thing, holders=tuple(
            (place, who) for place, h in one.holders
            for who in (_meant(h, before_it) if h in _INSTEAD else (named.get(h, h),))))
        if one.thing == thing is not None and said is None:  # («отдал Оле 2»)
            kinds.setdefault((doing, thing), next(
                (k for (_, w), k in reversed(kinds.items()) if w == thing), ()))
        if not told or told[-1].doing != doing:
            thing = one.thing or thing
        # whoever does the doing is spoken of next, before the others in it
        first = [named[h] for place, h in one.holders if h in named and place != "subject"]
        first += [named[h] for place, h in one.holders if h in named and place == "subject"]
        before_it = [p for p in before_it if p[0] not in first] + [
            (h, _sex(people[k])) for h in first for k in named if named[k] == h]
        told.append(one)
    return _of_kinds(told, kinds)


def _sex(person: ConceptArgument) -> str | None:
    return dict(person.head.features).get("gender")


def _meant(instead: str, people: list[tuple[str, str | None]]) -> tuple[str, ...]:
    """Who «он» is: the last one spoken of whom it can be said of. «Они» are the two spoken of."""
    of = _INSTEAD[instead]
    if of is None:
        return tuple(who for who, _ in people) if len(people) == 2 else (_ASKED,)
    return next(((who,) for who, sex in reversed(people) if sex in {of, None}), (_ASKED,))


def left_open(thoughts: list[ClauseThought], told: list[Told], numbers: Mapping[str, int]) -> bool:
    """Something was done with what is asked about, and how much of it was not heard: «взял
    половину яиц», «груши сгнили», «положил ещё столько же». To go on as if nothing had been done
    is to give a wrong number. ``told``: what ``heard`` made of the thoughts, the question last."""
    (question, *_), asked = [t for t in thoughts if t.clause_kind == "question"][-1:], told[-1]
    where = next((d.argument for d in question.dependencies if _many(d.argument, numbers)[1]), None)
    if where is None or asked.thing is None:
        return False
    meant, about = _may_be(where), False
    counted = {t.thing for t in told if t.many is not None}
    for doing, thought in enumerate(thoughts):
        if thought is question or thought.negated:
            continue
        own = [t for t in told if t.doing == doing]
        if thought.predicate_class == "copular" or thought.predicate.lemma == "быть":
            about = any(t.thing == asked.thing for t in own)
            continue
        lasts = dict(thought.predicate.features).get("aspect") == "imperfective"
        loose = [(role, a) for role, a in map(_as_counted, thought.dependencies)
                 if role not in {"manner", "time", MEASURE} and not _many(a, numbers)[1]]
        for role, thing in loose:
            named = [w for w in (thing.head, *thing.postmodifiers) if meant & frozenset(
                r.lemma for r in _nouns(w.surface.casefold()))]
            if not named or lasts and (role == "subject" or thought.semantic_time.tense != "past"):
                continue
            if named[0] is not thing.head or role != "direct_object":
                return True
        things = [a for r, a in loose if r == "direct_object" and not a.preposition]
        if about and not lasts and not any(t.many is not None for t in own) and (
                dict(thought.predicate.features).get("transitivity") == "transitive") and (
                    not things or all(a.head.lemma not in counted and not meant & _may_be(a)
                                      and a.head.part_of_speech != "pronoun" for a in things)):
            return True  # said right after them, it may be of them («съел половину»)
        about = any(t.thing == asked.thing for t in own)
    return False


def _nouns(word: str):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return [r for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.part_of_speech == "noun"]


def went_past(line: str, thoughts: Iterable[ClauseThought], numbers: Mapping[str, int]) -> bool:
    """An amount of the line is in none of its thoughts: a part of the story was not heard, and
    what is reckoned without it would be wrong."""
    kept = [w for t in thoughts for role, a in map(_as_counted, t.dependencies)
            if role != "unread" for w in (a.head, *a.modifiers, *a.postmodifiers)]
    words = {w.surface.casefold() for w in kept}
    if any((_number(w, numbers) or 0) > 1 and w not in words
           for w in re.findall(r"[^\W\d_]+", line.casefold())):
        return True
    said = re.findall(r"\d+", line)
    for word in kept:
        for n in re.findall(r"\d+", word.surface):
            if n in said:
                said.remove(n)
    return bool(said)


_INSTEAD = {"он": "masculine", "она": "feminine", "оно": "neuter", "они": None}
