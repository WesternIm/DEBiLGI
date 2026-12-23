"""From what the mind read in a line to the amounts told in it (``stories.Told``).

Only the shape of a thought is looked at: which of its things is counted and who else takes part.
What a doing means for the heaps is not here; that is learnt."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace

from debilgi.language.joined import BESIDE
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument
from debilgi.reckoning.stories import _ASKED, Told

_COUNTED_PLACES = ("direct_object", "subject", "predicate_complement", "topic", "manner")
_WHO_PLACES = frozenset({"subject", "indirect_object", "topic", "location"})


def number_words(count: Iterable[str]) -> dict[str, int]:
    """The words a child counts by, in order: each is as many as were said up to it."""
    return {word: n for n, word in enumerate(count, 1)}


def _many(argument: ConceptArgument, numbers: Mapping[str, int]) -> tuple[int | str | None, bool]:
    """(how many, whether anything is said of it)"""
    for word in (*argument.modifiers, *argument.postmodifiers):
        if word.surface.isdigit():
            return int(word.surface), True
        if word.lemma == "сколько":
            return _ASKED, True
        if (n := _number(word.surface, numbers)) is not None:
            return n, True
    if argument.head.lemma == "сколько":
        return _ASKED, True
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


def _per(when: str) -> str | None:
    """«4 километра в час»: the thing one of which the amount is told of."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = when.split()
    return next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(words[1])
                 if r.part_of_speech == "noun" and r.case == "accusative"), None) if (
                     len(words) == 2 and words[0] == "в") else None


def told_of(thought: ClauseThought, numbers: Mapping[str, int]) -> Told | None:
    """The amount a thought tells of or asks for. ``None``: it tells of none."""
    places = [(d.role, d.argument) for d in thought.dependencies]
    counted = [(role, a, many) for role, a in places
               for many, said in [_many(a, numbers)] if said]
    each = None
    if len(counted) > 1 and (one := next((c for c in counted if c[2] == 1), None)):
        each, counted = one[1].head.lemma, [c for c in counted if c is not one]
    if len(counted) == 1:
        role, thing, many = counted[0]
    else:
        # «Петя отдал яблоки»: some of them
        some = [(r, a) for r, a in places if r == "direct_object" and not a.preposition]
        if len(some) != 1 or counted or thought.clause_kind == "question":
            return None
        (role, thing), many = some[0], None
    # «отдал Оле 2»: a bare number stands by whoever it was said after
    bare = any(w.part_of_speech == "mark" and w.surface.isdigit() for w in thing.postmodifiers
               ) or thing.head.part_of_speech == "pronoun"  # («8 он отдал Лёше»)
    own = thing.head.lemma not in {"сколько"} and not bare
    verb = thought.predicate.lemma
    if thought.predicate_class == "copular" or verb == "быть":
        verb = "быть " + (thought.semantic_time.tense or dict(thought.predicate.features).get(
            "tense") or "present")
    per = next((unit for r, a in places if r == "time" and (unit := _per(a.head.surface))), None)
    who = tuple(sorted(
        (f"{r} {a.preposition or ''}".strip(), a.head.lemma) for r, a in (
            (role.removeprefix(BESIDE), a) for role, a in places)
        if r in _WHO_PLACES and (a is not thing or bare) and a.head.lemma != each))
    return Told(verb, who, thing.head.lemma if own else None, many,
                "" if bare or role == "manner" else role, per, each,
                thought.clause_kind == "question")


def heard(thoughts: Iterable[ClauseThought], numbers: Mapping[str, int]) -> list[Told]:
    """What a story tells, in the order told: «он» is whoever was named last, «отдал Оле 2» is
    of what was counted last."""
    told: list[Told] = []
    thing, before_it = None, []
    knows: dict[str, frozenset[str]] = {}
    known: dict[str, frozenset[str]] = {}
    for thought in thoughts:
        if (one := told_of(thought, numbers)) is None:
            continue
        said = next((d.argument for d in thought.dependencies
                     if d.argument.head.lemma == one.thing), None)
        if said is not None:
            one = replace(one, thing=_same_thing(one.thing, _may_be(said), known))
        before = told[-1] if told else None
        if one.asks and before is not None and before.asks and replace(
                one, holders=before.holders) == before:
            # «Сколько у Пети и Оли?»: the mind asks it of each, and it is asked of both
            told[-1] = replace(before, holders=(*before.holders, *one.holders))
            continue
        people = {d.argument.head.lemma: d.argument for d in thought.dependencies
                  if d.role in _WHO_PLACES}
        named = {}
        for _, h in one.holders:
            if h not in _INSTEAD and h in people:
                named[h] = _same_thing(h, _may_be(people[h]), knows)
        one = replace(one, thing=one.thing or thing, holders=tuple(
            (place, who) for place, h in one.holders
            for who in (_meant(h, before_it) if h in _INSTEAD else (named.get(h, h),))))
        thing = one.thing or thing
        # whoever does the doing is spoken of next, before the others in it
        first = [named[h] for place, h in one.holders if h in named and place != "subject"]
        first += [named[h] for place, h in one.holders if h in named and place == "subject"]
        before_it = [p for p in before_it if p[0] not in first] + [
            (h, _sex(people[k])) for h in first for k in named if named[k] == h]
        told.append(one)
    return told


def _sex(person: ConceptArgument) -> str | None:
    return dict(person.head.features).get("gender")


def _meant(instead: str, people: list[tuple[str, str | None]]) -> tuple[str, ...]:
    """Who «он» is: the last one spoken of whom it can be said of. «Они» are the two spoken of."""
    of = _INSTEAD[instead]
    if of is None:
        return tuple(who for who, _ in people) if len(people) == 2 else (_ASKED,)
    return next(((who,) for who, sex in reversed(people) if sex in {of, None}), (_ASKED,))


def went_past(line: str, thoughts: Iterable[ClauseThought], numbers: Mapping[str, int]) -> bool:
    """An amount of the line is in none of its thoughts: a part of the story was not heard, and
    what is reckoned without it would be wrong."""
    thoughts = tuple(thoughts)
    words = {w.surface.casefold() for t in thoughts for d in t.dependencies for w in (
        d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)}
    if any((_number(w, numbers) or 0) > 1 and w not in words
           for w in re.findall(r"[^\W\d_]+", line.casefold())):
        return True
    said = re.findall(r"\d+", line)
    for word in (w for t in thoughts for d in t.dependencies for w in (
            d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)):
        for n in re.findall(r"\d+", word.surface):
            if n in said:
                said.remove(n)
    return bool(said)


_INSTEAD = {"он": "masculine", "она": "feminine", "оно": "neuter", "они": None}
