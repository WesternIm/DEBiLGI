"""What may be so, and nobody told (``DEBILGI_THOUGHT_SURPRISE`` with ``DEBILGI_THOUGHT_PARTS``).

A layer of its own over what is known. Asked of something nobody told, the agent looks at others it
knows it of, and at what they have in common with the one asked of: «Мурка, Барсик и Рыжик кошки,
и все любят рыбу; Пушок тоже кошка». What goes together so in the cases it knows, more often
than it would by chance, is supposed of this one too. A few it was not so with do not undo that:
they are kept beside it, by their own names; where they are many, there is nothing to suppose.

A supposition is made anew from the records each time it is asked for: a case taken back changes it
at once. It is never kept among the facts, nothing is concluded from it, and it is always said as
one («наверное»). Which things tell of which is counted, never listed here.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

MARK = "supposed_from:"
_TOLD = 5        # so many of them are named when it is asked why
_AS_A_COIN = 1 / 8  # so likely, at most, a coin would fall one way as often: three of three, five
                    # of six
_BY_CHANCE = 0.1  # so likely, at most, are such cases where nothing goes together at all
_SKIP = frozenset({"unread", "content", "condition", "time"})
_EVERY = frozenset({"весь", "каждый", "любой"})
_ANYONE = frozenset({"я", "ты", "мы", "вы", "кто", "кто-то", "он", "она", "оно", "они", "это"})


@dataclass(frozen=True, slots=True)
class Supposition:
    thought: ClauseThought      # what is supposed, as a statement
    shared: ClauseThought       # what the one asked of has in common with the cases
    # each it was so in: (the same told of another, that it was so)
    cases: tuple[tuple[ClauseThought, ClauseThought], ...]
    but: tuple[tuple[ClauseThought, ClauseThought], ...]  # and those it was not so in
    tried: int                  # how many things in common were looked at
    chance: float               # how likely such cases are if nothing goes together


def _named(argument: ConceptArgument) -> tuple:
    return (argument.head.lemma, tuple(sorted(m.lemma for m in argument.modifiers)),
            tuple(m.lemma for m in argument.postmodifiers))


def _told_of(thought: ClauseThought) -> tuple | None:
    """(who it is told of, what is told of them)."""
    places = {d.role: d.argument for d in thought.dependencies}
    who = places.pop("subject", None)
    if (who is None or thought.clause_kind != "statement" or not (
            places or thought.predicate_class == "lexical") or _SKIP & set(places)
            or who.head.lemma in _ANYONE
            # (what was told a while ago was a case, whether or not it still holds)
            or "guess" in thought.evidence and "told_long_ago" not in thought.evidence
            or any(m.lemma in _EVERY for m in who.modifiers)):
        return None
    return _named(who), (thought.predicate.lemma, frozenset(
        (role, a.preposition or "", _named(a)) for role, a in places.items()))


def _as_often(times: int, of: int, share: float) -> float:
    """How likely a thing that is so in such a share comes so at least this often."""
    return sum(math.comb(of, n) * share**n * (1 - share) ** (of - n) for n in range(times, of + 1))


def not_all(question: ClauseThought, known: Iterable[ClauseThought]) -> tuple | None:
    """«Все кошки любят рыбу?», and one it knows to be a cat was told not to: (that it was told
    not to, that it is a cat). One such case settles it, however many are the other way."""
    who = next((d.argument for d in question.dependencies if d.role == "subject"), None)
    if question.focus_role is not None or who is None or not any(
            m.lemma in _EVERY for m in who.modifiers):
        return None
    kind = _named(replace(who, modifiers=tuple(
        m for m in who.modifiers if m.lemma not in _EVERY)))
    asked = (question.predicate.lemma, frozenset(
        (d.role, d.argument.preposition or "", _named(d.argument))
        for d in question.dependencies if d.role != "subject"))
    of_kind, so = {}, {}
    for thought in known:
        if "guess" in thought.evidence or (of := _told_of(thought)) is None:
            continue
        if of[1] == ("быть", frozenset({("predicate_complement", "", kind)})):
            of_kind[of[0]] = thought
        elif of[1] == asked:
            so[of[0]] = thought
    return next(((so[one], of_kind[one]) for one in so if one in of_kind
                 and not of_kind[one].negated and so[one].negated != question.negated), None)


def suppose(question: ClauseThought, known: Iterable[ClauseThought]) -> Supposition | None:
    """What may be so of the one asked of, by what is known of others; ``None`` where nothing
    known speaks for it."""
    places = {d.role: d.argument for d in question.dependencies}
    who, focus = places.get("subject"), question.focus_role
    if who is None or focus == "subject" or who.head.lemma in _ANYONE or _SKIP & set(places) or (
            focus is not None and focus not in places) or len(places) < 2 and (
            question.predicate_class != "lexical"):
        return None
    asked_of, frame = _named(who), (question.predicate.lemma, frozenset(
        (role, a.preposition or "", _named(a)) for role, a in places.items()
        if role not in {"subject", focus}), focus)
    told: dict = defaultdict(dict)     # who → what is told of them → (is it so, the thought)
    others_told = []
    for thought in known:
        if (of := _told_of(thought)) is not None:
            told[of[0]][of[1]] = (not thought.negated, thought)
        else:
            others_told.append(thought)
    own = {what: thought for what, (so, thought) in told.get(asked_of, {}).items() if so}
    if focus is None and dict(who.head.features).get("number") == "plural" and (
            who.head.part_of_speech == "noun"):
        # «Кошки любят рыбу?», «Все кошки любят рыбу?»: of the ones it knows to be cats
        kind = ("быть", frozenset({("predicate_complement", "", _named(replace(
            who, modifiers=tuple(m for m in who.modifiers if m.lemma not in _EVERY))))}))
        if (one := next((of[kind][1] for of in told.values() if of.get(kind, (False,))[0]),
                        None)) is not None:
            own[kind] = one

    from debilgi.language.nuances import SECOND, sense_of
    from debilgi.language.what_kind import asked_of as kind_asked
    from debilgi.language.what_kind import qualities_of

    of_kind = kind_asked(question)     # («Какого цвета …?»)
    such = qualities_of(of_kind) if of_kind else None

    everyone = [t for of in told.values() for _, t in of.values()] + others_told
    kinds = {one: {a[2][0] for (doing, rest), (so, _) in of.items() if so and doing == "быть"
                   for a in rest if a[0] == "predicate_complement"} for one, of in told.items()}
    for one, of in told.items():
        for what in [w for w in of if w[0] == "быть"]:
            who_is = next((d.argument for d in of[what][1].dependencies if d.role == "subject"),
                          None)
            if who_is is not None and any(a[0] == "predicate_complement" and sense_of(
                    who_is, a[2][0], kinds[one], everyone)[0] == SECOND for a in what[1]):
                del of[what]           # of another sense of the word: not what these are
                if one == asked_of:
                    own.pop(what, None)

    def as_asked(what) -> tuple | None:
        """What is told, as an answer to the question: (the asked place, in it)."""
        predicate, rest = what
        if predicate != frame[0]:
            return None
        if focus is None:
            return (None,) if rest == frame[1] else None
        there = [r for r in rest if r[0] == focus and (such is None or r[2][0] in such)]
        return (there[0],) if len(there) == 1 and rest - {there[0]} == frame[1] else None

    def several(whose) -> bool:
        """Do they have more than one thing in some place of such a thing told?"""
        places = [{(r[0], r[1]) for r in rest} for (predicate, rest), (so, _) in whose.items()
                  if so and predicate == frame[0]]
        return any(p == q for n, p in enumerate(places) for q in places[:n])

    if focus is None and any(so and what[0] == frame[0] and {r[:2] for r in what[1]} == {
            r[:2] for r in frame[1]} for what, (so, _) in told.get(asked_of, {}).items()) and (
            not any(several(of) for of in told.values())):
        return None                    # something else is told of them there, and all have but one

    answers: dict = {}                 # who → what the question gets of them
    for one, of in told.items():
        if one == asked_of:
            continue
        got = [(value[0], so, thought) for what, (so, thought) in of.items()
               if (value := as_asked(what)) is not None and (so or focus is None)]
        if len(got) == 1:
            answers[one] = got[0]
    in_common = [what for what in own if as_asked(what) is None and any(
        told[one].get(what, (False,))[0] for one in answers)]
    best = None
    for what in in_common:
        cases = {one: got for one, got in answers.items() if told[one].get(what, (False,))[0]}
        if not cases:
            continue
        (mostly, times), = Counter(got[:2] for got in cases.values()).most_common(1)
        # (of all the colours there are, one of its kind has this one, and none another)
        alike = of_kind and times == len(cases) and what[0] == "быть" and any(
            r[0] == "predicate_complement" for r in what[1])
        if not alike and _as_often(times, len(cases), 0.5) > _AS_A_COIN:
            continue                   # too few, or so with too few of them
        others = [got[:2] == mostly for one, got in answers.items() if one not in cases]
        # by chance it would be so as often as it is with the ones that do not have it in common
        chance = 0.0 if not others else len(in_common) * _as_often(
            times, len(cases), (sum(others) + 1) / (len(others) + 2))
        # what holds the oftenest is gone by, and of those what holds for the most
        worth = (times + 1) / (len(cases) + 2), -chance
        if chance <= _BY_CHANCE and (best is None or worth > best[0]):
            best = worth, what, mostly, cases
    if best is None:
        return None
    (_, chance), what, mostly, cases = best
    not_so = {one: got for one, got in cases.items() if got[:2] != mostly}
    cases = {one: got for one, got in cases.items() if one not in not_so}
    _, so, like = next(iter(cases.values()))
    filled = question.dependencies if focus is None else tuple(
        replace(d, argument=next(x.argument for x in like.dependencies if x.role == focus))
        if d.role == focus else d for d in question.dependencies)
    return Supposition(
        replace(question, clause_kind="statement", focus_role=None, negated=not so,
                dependencies=filled, evidence=("guess", MARK + own[what].predicate.lemma)),
        own[what], tuple((told[one][what][1], got[2]) for one, got in cases.items()),
        tuple((told[one][what][1], got[2]) for one, got in not_so.items()),
        len(in_common), -chance)


def told_together(grounds: Iterable[ClauseThought], supposed: ClauseThought) -> list[ClauseThought]:
    """What a supposition rests on, said shortly: that it was so with all of them, and what the
    one it is of has in common with them («Олег, Иван и Глеб пьют чай. Олег, Иван, Глеб и Егор
    живут в Омске»); or else with whom it was not («… Клёпа не любит рыбу»)."""
    from debilgi.language.joined import together

    so, but, shared = [], [], []
    for thought in grounds:
        (shared if (thought.predicate.lemma, len(thought.dependencies)) != (
            supposed.predicate.lemma, len(supposed.dependencies)) else so if (
            thought.negated == supposed.negated) else but).append(thought)
    if not so:
        return []
    who = next((_named(d.argument) for d in supposed.dependencies if d.role == "subject"), None)
    of_it = [t for t in shared if any(
        d.role == "subject" and _named(d.argument) == who for d in t.dependencies)]
    first = together(so[:_TOLD], "subject") or so[0]
    if but:
        return [first, together(but[:_TOLD], "subject") or but[0]]
    then = together([*(t for t in shared if t not in of_it), *of_it][-_TOLD - 1:], "subject")
    return [first, *([then] if then is not None else of_it[:1])]
