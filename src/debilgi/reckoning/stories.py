"""Heaps told of in words: «У Пети было 5 яблок. Петя отдал 2 яблока. Сколько осталось?»

The line is read by the same mind as any other; here its thoughts become heaps. A heap is of
someone's things, and what a word does to it («отдать» to the one who does it, to the one it is
done for) is found from told cases, as one of the ways of ``heaps``: no word and no sort of sum is
known beforehand. A heap nobody told the size of is a letter, so that a story told from its end
is an equation («отдал 2, осталось 3»), and it is turned round like any formula.

What no single heap holds (a price, a speed, two heaps together) is found as a dependence between
the amounts of a story (``Formula``): which of them, and tied by what. It too is turned round.
What one formula gives is told to the next, back from what is asked («500, купил 8 по 45, сколько
осталось?»). Formulas made alike (a price, a speed, rows) have one skeleton, and it is known again
in words the lesson never had («печатает 12 листов в минуту»). What is told beside another heap
(«на 6 больше») is reckoned from that heap. Where a part of the story may touch the heap asked of
and nobody told how, the answer is not known.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace

from debilgi.reckoning.heaps import Tree, Turns, find, trees, unlike

NOW, START, NOTHING = "now", "start", "nothing"
_ASKED = "?"
EACH = "каждый"
FROM = "from"  # the place in a doing of the one heap it may have been out of
_OFTEN_ENOUGH = 3
_TRIED = ((12, 3), (20, 4), (30, 5))  # (had, n) by which two effects are told apart
_PROBES = (211, 340, 517)  # what a letter may be, to see whether anything hangs on it


class NotTold(Exception):
    """Something the answer hangs on was not told; the message says what."""


class CannotBe(Exception):
    """The story cannot be: something was taken that was not there. ``told``: by which doing."""

    def __init__(self, what: str, told: Told | None = None) -> None:
        super().__init__(what)
        self.told = told


_MOST_WAYS = 1000  # so many ways to understand a few words at once


@dataclass(frozen=True)
class Told:
    """One doing with an amount in it: who and what takes part, of what thing and how many."""

    verb: str
    holders: tuple[tuple[str, str], ...]  # (place in the doing, who)
    thing: str | None
    many: int | str | None  # a number, ``?`` for what is asked, ``None``: some
    place: str = ""  # where in the doing the amount stands
    per: str | None = None  # «4 километра в час»
    each: str | None = None  # «одна груша»: what one of is told of
    asks: bool = False
    beside: str | None = None  # «на 6 больше»: told beside another heap, and how
    than: str | None = None  # whose that other heap is
    lasts: bool = False  # «сидело 8 воробьёв»: it goes on, and nothing changes by it
    doing: int = -1  # which doing of the story tells it

    @property
    def unit(self) -> str | None:
        return self.per or self.each


def _places(told: Told):
    if told.beside:  # what such words mean does not hang on the doing
        return [(f"|{told.beside}", who) for _, who in told.holders]
    if " " in told.place:  # «купил 2 груши за 4 рубля»: to the roubles it does another thing
        return [(f"{told.verb}/{place} {told.place}", who) for place, who in told.holders]
    return [(f"{told.verb}/{place}", who) for place, who in told.holders]


# what a word does to a heap: it says how many are there now or were at the start, changes them by
# a tree of «had» and «n», or does nothing to them
Effect = str | Tree
_EFFECTS: tuple[Effect, ...] = (NOW, START, NOTHING, *unlike(trees(("had", "n"), 2)))
# «на 6 больше»: how many there are comes of another heap and what was said
_BESIDE: tuple[Effect, ...] = unlike(trees(("other", "n"), 2))


@dataclass(frozen=True)
class Formula:
    """One amount of a story by others. An amount is known by its doing and place; ``ties`` are
    the things and people that must be the same between them."""

    out: tuple
    tree: Tree
    ties: frozenset

    @property
    def amounts(self) -> dict[str, tuple]:
        return {n: eval_name(n) for n in self.tree.names}


def name_of(key: tuple) -> str:
    return "\t".join(key)


def eval_name(name: str) -> tuple:
    return tuple(name.split("\t"))


def _key(told: Told) -> tuple:
    return told.verb, told.place, "per" if told.per else "", "each" if told.each else ""


def _tie(one: Told, other: Told) -> frozenset:
    """What two amounts share: which of the one's sides is which of the other's."""
    sides = [{"thing": t.thing, "per": t.per, "each": t.each, **{
        f"who:{place}": who for place, who in t.holders}} for t in (one, other)]
    return frozenset((a, b) for a, x in sides[0].items() for b, y in sides[1].items()
                     if x is not None and x == y)


def _side(told: Told, side: str) -> str | None:
    return dict(told.holders).get(side[4:]) if side.startswith("who:") else getattr(told, side)


def _plainly(story, asked: Told) -> tuple[tuple[Told, ...], Told]:
    """The story with what its shape leaves to be seen. «Билет стоит 300», and tickets are counted:
    it is told of one of them. «Улетело 3 воробья», and there is one heap of them: they were of
    it. The same goes for what is asked («каждый внук», «сколько осталось?»)."""
    story = tuple(story)
    counted = {t.thing for t in (*story, asked) if t.many is not None and not t.unit}

    def of_one(told: Told) -> Told:
        one = next((h for _, h in told.holders if h in counted and h != told.thing), None)
        return told if one is None or told.unit or told.many is None else replace(
            told, each=one, holders=tuple(h for h in told.holders if h[1] != one))

    story, asked = tuple(map(of_one, story)), of_one(asked)
    if asked.thing and not asked.unit and len(asked.holders) == 1 and asked.holders[0][1] == EACH:
        # («… между 3 детьми. Сколько получил каждый?»: each of those that were counted)
        others = {t.thing for t in story if t.many is not None and t.thing != asked.thing}
        if len(others) == 1:
            asked = replace(asked, each=others.pop(), holders=())
    if asked.unit:
        return story, asked
    story, takers = _taken_from(story, asked)
    owners = {h for t in story if t.thing == asked.thing and not t.unit for _, h in t.holders}
    owners -= takers - {h for _, h in asked.holders}
    bare = [t for t in story if t.thing == asked.thing and not t.holders and not t.unit]
    if asked.holders and len(asked.holders) == 1:
        # «В автобусе ехало 20. На остановке вышли 6»: the stop is no heap of people
        whose = asked.holders[0][1]
        passing = {h for t in story if t.thing == asked.thing and t.place == "subject"
                   and t.holders and not t.lasts and not t.verb.startswith("быть ")
                   for p, h in t.holders if p.startswith("location") and h != whose}
        owners -= passing
    else:
        whose, passing = next(iter(owners), ""), set()
    if owners - {whose} or not (bare or passing or not asked.holders):
        return story, asked
    return tuple(replace(t, holders=(("", whose),)) if t in bare or (
        t.thing == asked.thing and {h for _, h in t.holders} & passing) else t for t in story), (
            asked if asked.holders else replace(asked, holders=(("", whose),)))


def _taken_from(story: tuple[Told, ...], asked: Told) -> tuple[tuple[Told, ...], set[str]]:
    """«В корзине 24 яйца. Повар взял 5 яиц»: where one heap of them was told of, and someone who
    was told to have none did something with some, that heap has a place in his doing too
    (``FROM``); what is done to it from there is learnt as for any other place. And who they are."""
    heaps, takers, out = set(), set(), []
    for told in story:
        if told.thing == asked.thing and not told.unit and told.many is not None:
            doer = told.holders[0][1] if len(told.holders) == 1 and (
                told.holders[0][0] == "subject") else None
            if doer and told.place == "direct_object" and not told.lasts and len(heaps) == 1 and (
                    doer not in heaps) and told.beside is None:
                takers.add(doer)
                told = replace(told, holders=(*told.holders, (FROM, *heaps)))
            else:
                heaps |= {h for _, h in told.holders}
        out.append(told)
    return tuple(out), takers


@dataclass
class Stories:
    effects: dict[str, Effect] = field(default_factory=dict)
    formulas: list[Formula] = field(default_factory=list)
    skeleton: Tree | None = None  # «so many of a thing for one of another», whatever the words
    of_each: set[str] = field(default_factory=set)  # «6 рядов по 4»: places that say so
    alike: set[str] = field(default_factory=set)  # «3 груши стоят 6»: doings that say so of each
    most: set[str] = field(default_factory=set)  # «можно»: asks the most that is not too many
    together: Tree | None = None
    turns: Turns = field(default_factory=Turns)
    # «осталось»: asked with that word there were always fewer than at first, with how many cases
    fewer: dict[str, int] = field(default_factory=dict)
    supposed: str | None = None  # the doing whose effect the last answer only supposed

    # learning

    @classmethod
    def learn(cls, cases) -> Stories:
        """``cases``: (the story as ``Told``s, the question as one, the answer)."""
        self = cls()
        self.add(cases)
        return self

    def add(self, cases) -> None:
        """More cases: words not known yet get their meaning, those known keep theirs."""
        cases = [(*_plainly(story, asked), answer) for story, asked, answer in cases]
        single = [c for c in cases if len({who for _, who in c[1].holders}) == 1]
        self._learn_effects(single)
        self._learn_fewer(single)
        rest = [c for c in single if not self._comes_out(c)]
        self._learn_formulas(rest)
        self._learn_skeleton()
        self._learn_of_each([c for c in rest if not self._answered(c)])
        self._learn_alike([(*_plainly(*c[:2]), c[2]) for c in cases])
        self._learn_most([(*_plainly(*c[:2]), c[2]) for c in cases])
        pairs = [c for c in cases if c not in single and len(c[1].holders) == 2]
        if pairs:
            self.together = find([({"one": a, "other": b}, answer) for story, asked, answer in pairs
                                  for a, b in [[self._heap_asked(story, replace(
                                      asked, holders=(h,))) for h in asked.holders]]], 2)

    def _learn_fewer(self, cases) -> None:
        for story, asked, answer in cases:
            first = next((t.many for t in story if t.thing == asked.thing and not t.unit
                          and isinstance(t.many, int)), None)
            if first is None or self.fewer.get(asked.verb) == 0:
                continue
            self.fewer[asked.verb] = self.fewer.get(asked.verb, 0) + 1 if answer < first else 0

    def _takes_away(self, story, asked: Told, told: Told, who: str) -> Tree | None:
        """«Отправил 4 письма. Сколько осталось?»: what the word does nobody told, but asked so,
        there must be fewer, and nothing else in the story could have made them so."""
        if self.fewer.get(asked.verb, 0) < _OFTEN_ENOUGH or told.unit or told.lasts or any(
                t is not told and t.thing == told.thing and self._effect(place, t) not in {
                    NOW, START, NOTHING} for t in story for place, h in _places(t) if h == who):
            return None
        known = {id(e): e for e in self.effects.values() if isinstance(e, Tree)
                 and set(e.names) == {"had", "n"}}
        less = {tuple(e({"had": had, "n": n}) for had, n in _TRIED): e
                for e in known.values()
                if all((left := e({"had": had, "n": n})) is not None and left < had
                       for had, n in _TRIED)}
        return next(iter(less.values())) if len(less) == 1 else None

    def _comes_out(self, case) -> bool:
        story, asked, answer = case
        try:
            return self._heap_asked(story, asked) == answer
        except (NotTold, CannotBe):
            return False

    def _learn_effects(self, cases) -> None:
        """Each word its effect, so that every case comes out. A word for which more than one
        would do stays unknown; a case no effects fit is of another sort and left out. What one
        round settles, the next stands on."""
        known = -1
        while known < len(self.effects):
            known = len(self.effects)
            self._learn_round(cases)

    def _learn_round(self, cases) -> None:
        open_ = []
        for story, asked, answer in cases:
            who, thing = asked.holders[0][1], asked.thing
            if asked.unit or not any(t.thing == thing and not t.unit and (
                    who in {h for _, h in t.holders}) for t in story):
                continue  # his heap was not told of: it comes of other things
            words = {place for t in (*story, asked) for place, h in _places(t)
                     if h == who and t.thing == thing and self._effect(place, t) is None}
            open_.append((sorted(words), (story, asked, answer)))
        # words that meet each other in cases are settled together
        groups: list[tuple[set, list]] = []
        for words, case in open_:
            joined = [g for g in groups if g[0] & set(words)]
            for g in joined:
                groups.remove(g)
            groups.append((set(words).union(*(g[0] for g in joined)),
                           [c for g in joined for c in g[1]] + [case]))
        for words, held in groups:
            fits = self._fitting(sorted(words), held)
            for word in words:
                said = {id(f[word]) if isinstance(f[word], Tree) else f[word]: f[word]
                        for f in fits}
                if len(said) == 1:
                    self.effects[word] = next(iter(said.values()))

    def _fitting(self, words, cases) -> list[dict[str, Effect]]:
        """All ways to give the words effects with which every case comes out."""
        needs = [({p for t in (*c[0], c[1]) for p, h in _places(t)
                   if h == c[1].holders[0][1] and t.thing == c[1].thing
                   and self._effect(p, t) is None} & set(words), c) for c in cases]
        words = sorted(words, key=lambda w: -sum(w in n for n, _ in needs))
        found: list[dict[str, Effect]] = [{}]
        done: set = set()
        for word in words:
            done.add(word)
            ready = [c for n, c in needs if word in n and n <= done]
            grown = []
            for so_far in found:
                for effect in _BESIDE if word.startswith("|") else _EFFECTS:
                    tried = {**so_far, word: effect}
                    trial = Stories({**self.effects, **tried}, turns=self.turns)
                    if all(trial._comes_out(c) for c in ready):
                        grown.append(tried)
            if len(grown) > _MOST_WAYS:
                return []  # (nothing tells them apart, and trying them all has no end)
            found = grown
        return found

    def _learn_formulas(self, cases) -> None:
        groups = defaultdict(list)
        for story, asked, answer in cases:
            kept = [t for t in story if isinstance(t.many, int)]
            keys = tuple(sorted(map(_key, kept)))
            if kept and len(set(keys)) == len(keys):
                groups[_key(asked), keys].append((kept, asked, answer))
        for (out, _), held in groups.items():
            tree = find([({name_of(_key(t)): t.many for t in kept}, answer)
                         for kept, _, answer in held], 3)
            if tree is None or len(held) < 2 or len(tree) < 2:
                continue
            ties = None
            for kept, asked, _ in held:
                by = {name_of(_key(t)): t for t in kept} | {name_of(out): asked}
                used = sorted({*tree.names, name_of(out)})
                here = {(a, b, tie) for a, b in itertools.combinations(used, 2)
                        for tie in _tie(by[a], by[b])}
                ties = here if ties is None else ties & here
            self.formulas.append(Formula(out, tree, frozenset(ties)))

    def _learn_skeleton(self) -> None:
        """What formulas of other words have in common: so many of a thing go with one of another
        («3 рубля» with «одна груша», «4 километра» with «час»). Where two different doings show
        the same tree over the same ties, the words are not what it hangs on."""
        seen: dict[int, tuple[Tree, set]] = {}
        for formula in self.formulas:
            if len(formula.tree.names) != 2 or formula.out[2] or formula.out[3]:
                continue
            keys = {name: eval_name(name) for name in formula.tree.names}
            rate = next((n for n, k in keys.items() if k[2] or k[3]), None)
            count = next((n for n, k in keys.items() if not (k[2] or k[3])), None)
            if rate is None or count is None:
                continue
            out = name_of(formula.out)
            ties = {(a, b, *t) for a, b, t in formula.ties} | {
                (b, a, t[1], t[0]) for a, b, t in formula.ties}
            if not {(rate, count, u, "thing") for u in ("per", "each")} & ties or (
                    rate, out, "thing", "thing") not in ties:
                continue
            tree = formula.tree.with_names({rate: Tree("rate"), count: Tree("count")})
            known = next((k for k, (t, _) in seen.items() if not unlike((t, tree))[1:]), len(seen))
            seen.setdefault(known, (tree, set()))[1].add(keys[rate][0])
        for tree, words in seen.values():
            if len(words) > 1:
                self.skeleton = tree

    def _answered(self, case) -> bool:
        try:
            return self.answer(*case[:2]) == case[2]
        except (NotTold, CannotBe):
            return False

    def _learn_of_each(self, cases) -> None:
        """A place in a doing with two amounts («по 4 конфеты») says how many go with one of the
        other, if every case that has it comes out so."""
        for place in {t.place for story, _, _ in cases for t in story} - {
                "subject"} - self.of_each:
            held = [c for c in cases if any(t.place == place for t in c[0])]
            self.of_each.add(place)
            if len(held) < 2 or not all(map(self._answered, held)):
                self.of_each.discard(place)

    def _learn_alike(self, cases) -> None:
        """«3 груши стоят 6 рублей», and 5 of them stand to that as each of the 3 does; 3 boys who
        ate 6 apples tell nothing of 5. A doing told in cases that come out so is of the first."""
        for verb in {t.verb for story, _, _ in cases for t in story} - self.alike:
            held = [c for c in cases if c[1].verb == verb and self._told_of_so_many(*c[:2])]
            self.alike.add(verb)
            if len(held) < 2 or not all(map(self._answered, held)):
                self.alike.discard(verb)

    def _learn_most(self, cases) -> None:
        """«Тетрадь стоит 40. Сколько можно купить на 100?»: nothing comes out even, and the answer
        was told all the same. A word asks for the most there can be, if every case comes out so."""
        for verb in {c[1].verb for c in cases} - self.most:
            held = [c for c in cases if c[1].verb == verb]
            odd = sum(not self._answered(c) for c in held)
            self.most.add(verb)
            if odd < 2 or not all(map(self._answered, held)):
                self.most.discard(verb)

    @staticmethod
    def _told_of_so_many(story, asked: Told) -> tuple[Told, Told] | None:
        """(so many of one thing, so many of what is asked) told by one doing, the same that is
        asked of: «3 груши стоят 6 рублей»."""
        here = {t.thing for t in story if t.doing == asked.doing} | {asked.each}
        for told in story:
            if told.doing != asked.doing and told.verb == asked.verb and not told.unit and (
                    told.thing in here) and isinstance(told.many, int):
                of = [t for t in story if t.doing == told.doing and t.thing == asked.thing
                      and not t.unit and isinstance(t.many, int)]
                if len(of) == 1:
                    return told, of[0]
        return None

    def _what_so_many_come_to(self, story, asked: Told) -> tuple[Told, Told] | None:
        """The same turned round: «3 билета стоят 900. Сколько билетов можно купить на 1500?»."""
        given = {t.thing for t in story if t.doing == asked.doing and not t.unit}
        pairs = [(a, b) for a in story for b in story if a.doing == b.doing != asked.doing
                 and a.verb in self.alike and a.thing == asked.thing and b.thing in given
                 and not (a.unit or b.unit or a.each or b.each or a.beside or b.beside)
                 and isinstance(a.many, int) and isinstance(b.many, int)]
        return pairs[0] if len(pairs) == 1 and asked.thing not in given else None

    def _of_each_told(self, story, asked: Told) -> tuple[Told, ...]:
        """The story with what one of them comes to, where one doing tells of several."""
        pair = self._told_of_so_many(story, asked) or self._what_so_many_come_to(story, asked)
        if pair is None:
            return story
        count, whole = pair
        turned = self.skeleton and self.turns.solved(self.skeleton, "out", "rate")
        if whole.verb not in self.alike or not turned or (
                rate := turned({"count": count.many, "out": whole.many})) is None:
            raise NotTold(name_of(_key(asked)))
        return tuple(replace(whole, many=rate, each=count.thing) if t is whole else t
                     for t in story if t is not count)

    def _each_said(self, story) -> tuple[Told, ...]:
        first = {}
        for told in story:
            first.setdefault(told.doing, told)
        def priced(told: Told) -> Told:
            """«купила 3 булки по 60» says what «одна булка стоит 60» does, where a formula goes
            from the one amount and the other."""
            bought = _key(first[told.doing])
            of_one = next((eval_name(n) for f in self.formulas if name_of(bought) in f.tree.names
                           for n in f.tree.names if eval_name(n)[3]), None)
            told = replace(told, each=first[told.doing].thing)
            return told if of_one is None else replace(
                told, verb=of_one[0], place=of_one[1], holders=())

        return tuple(priced(t) if t.place in self.of_each and not t.unit
                     and first[t.doing] is not t else t for t in story)

    # answering

    def answer(self, story, asked: Told) -> int:
        story, asked = _plainly(self._each_said(story), asked)
        story = self._of_each_told(story, asked)
        if asked.unit and (one := [t.many for t in story if t.thing == asked.thing and (
                t.unit == asked.unit and t.verb == asked.verb)]):
            return one[0]  # («3 груши стоят 6. Сколько стоит одна груша?»)
        if own := {t.thing for t in story if t.doing == asked.doing and t.doing >= 0}:
            # («Сколько рублей стоят 3 груши?»: it hangs on how many the question tells, and not
            # on how many somebody has)
            asked = replace(asked, holders=())
            story = tuple(t for t in story if t.thing not in own or t.unit
                          or t.doing == asked.doing)
        kinds = sorted({t.thing for t in story
                        if t.thing and t.thing.startswith(f"{asked.thing} ")})
        if kinds and self.together is not None and not asked.beside:
            # («3 красных яблока, 2 зелёных. Сколько яблок?»: of every kind of them)
            whole, *more = (self.answer(story, replace(asked, thing=kind)) for kind in kinds)
            for one in more:
                whole = self.together({"one": whole, "other": one})
            return whole
        if len(asked.holders) == 2 and self.together is not None and not asked.beside:
            one, other = (self._heap_asked(story, replace(asked, holders=(h,)))
                          for h in asked.holders)
            return self.together({"one": one, "other": other})
        missing: list[NotTold] = []
        for way in (self._heap_asked, self._by_formula, self._by_skeleton):
            if way == self._heap_asked and not asked.holders:
                continue
            try:
                return way(story, asked)
            except NotTold as lack:
                missing.append(lack)
        raise missing[0] from None

    def _effect(self, place: str, told: Told) -> Effect | None:
        """What a word does to the heap of whoever stands at that place. How many there are is
        said the same way of anyone who has them («у Пети», «в классе»)."""
        if place in self.effects or len(told.holders) != 1 or told.beside:
            return self.effects.get(place)
        said = {e for p, e in self.effects.items()
                if p.split("/")[0] == told.verb and e in (NOW, START)}
        return said.pop() if len(said) == 1 else None

    def _heap_asked(self, story, asked: Told) -> int:
        place, who = _places(asked)[0]
        if asked.beside:
            return self._how_far(story, asked)
        story = tuple(replace(t, holders=tuple(h for h in t.holders if h[0] != FROM)) if any(
            p == FROM for p, _ in t.holders) and f"{t.verb}/{FROM}" not in self.effects else t
            for t in story)  # (whether it is out of that heap, nobody told)
        effect = self._effect(place, asked)
        same = [t for t in story if t.thing == asked.thing and t.place == asked.place
                and not t.unit and (place, who) in _places(t)]
        story, used = self._grown(story, who, asked.thing)
        aside = [(i, t) for i, t in enumerate(story) if t.beside and t.thing == asked.thing
                 and t.verb == asked.verb and who in {h for _, h in t.holders}]
        if effect is None and len(aside) == 1 and not same:
            return self._beside(story, *aside[0], who)  # («Миша собрал на 5 больше, чем Коля»)
        if effect is None:
            # a word whose doing to the heap is not known still tells how many it was
            return self._all_of(same or [
                t for t in story if t.thing == asked.thing and (place, who) in _places(t)
                and not t.unit], place)
        if effect == NOTHING:
            raise NotTold(place)
        start = Tree("start")
        now, letters, equations = start, itertools.count(), []
        moments = [(start, None)]
        touched, changes = False, []  # (where in what doing, how many)
        settled = False  # so many were told just now, and nothing was told to happen since
        for at, told in enumerate(story):
            if told.thing is None and told.many is not None:
                raise NotTold(told.verb)  # so many of what?
            if told.thing != asked.thing:
                continue
            if told.unit is None and (not told.holders or _ASKED in {h for _, h in told.holders}):
                raise NotTold(f"{told.verb}: {told.thing}")  # whose they are was not said
            for where, holder in _places(told):
                if holder != who:
                    continue
                does = self._effect(where, told)
                if told.beside:
                    value = self._beside(story, at, told, who)
                    equations.append((now, Tree(str(value))))
                    now, touched = Tree(str(value)), True
                    continue
                if does is None and not touched and told.lasts and told.place == "subject" and (
                        dict((h, p) for p, h in told.holders)[who].startswith("location")):
                    does = START  # («На ветке сидело 8 воробьёв»: so many there were)
                if does is None and (does := self._takes_away(story, asked, told, who)):
                    self.supposed = told.verb
                if does is None:
                    raise NotTold(where)
                if does == NOTHING:
                    continue
                touched = True
                many = Tree(str(told.many)) if isinstance(told.many, int) else Tree(
                    f"x{next(letters)}")
                if does == NOW:
                    if not settled:  # («Было 20. Стало 25»: something came that was not told)
                        equations.append((now, many))
                    now = many
                elif does == START:
                    equations.append((start, many))
                else:
                    now = does.with_names({"had": now, "n": many})
                    changes.append((where, many))
                settled = does in (NOW, START)
                moments.append((now, told))
        if not touched:
            raise NotTold(f"{who}: {asked.thing}")
        other = self._through([t for t in story if t not in used], who, asked.thing) if (
            effect != START) else None
        if other is None and effect != START:
            other = self._not_priced(story, used, who, asked.thing)
        if other is not None:
            raise NotTold(f"{other.verb}: {other.thing}")
        if (whence := self._out_of(story, who, asked.thing)) is not None:
            raise NotTold(whence)
        known = self._settled(equations, moments)
        if effect == NOW:
            wanted = now
        elif effect == START:
            wanted = start
        elif told_so := [many for where, many in changes if where == place]:
            # («сколько нашёл?»): as many as was told of that very doing
            if len(told_so) > 1 and self.together is None:
                raise NotTold(place)
            wanted = told_so[0]
            for more in told_so[1:]:
                wanted = self.together.with_names({"one": wanted, "other": more})
        else:  # how many it was, by what it did to the heap
            if len(changes) > 1:
                raise NotTold(place)  # which of them did how much is not told
            turned = self.turns.solved(effect, "now", "n")
            if turned is None:
                raise NotTold(place)
            wanted = turned.with_names({"now": now, "had": start})
        return self._value(wanted, known, f"{who}: {asked.thing}")

    def _out_of(self, story, who: str, thing: str | None) -> str | None:
        """«Садовник взял 25 литров»: out of whose heap, when he was told to have none? It may be
        the one asked of. Of what does with the thing nobody knows what, it is not known either."""
        had: set[str] = set()
        for told in story:
            if told.thing != thing or told.unit or told.beside:
                continue
            places = _places(told)
            if who in {h for _, h in places}:
                had |= {h for _, h in places}
                continue
            for where, holder in places:
                if len(places) == 1 and holder not in had and self.effects.get(
                        f"{told.verb}/{FROM}", NOTHING) != NOTHING:
                    return where  # (out of one of two heaps, or how much was not heard)
                does = self._effect(where, told)
                if does is None:
                    if not told.lasts:
                        return where
                elif len(places) == 1 and isinstance(does, Tree) and holder not in had and (
                        left := does({"had": _PROBES[0], "n": 1})) is not None and (
                            left < _PROBES[0]):
                    return where
            had |= {h for _, h in places}
        return None

    def _beside(self, story, at: int, told: Told, who: str) -> int:
        """How many «на 6 больше» makes, by the heap it was told beside."""
        (where, _), = _places(told)
        if (does := self._effect(where, told)) is None or not isinstance(told.many, int):
            raise NotTold(where)
        try:
            other = self._other(story[:at], told, who)
        except NotTold:  # («Рома поймал на 5 больше, чем Витя. Витя поймал 7»)
            other = self._other((*story[:at], *story[at + 1:]), told, who)
        if (value := does({"other": other, "n": told.many})) is None:
            raise CannotBe(where, told)
        return value

    def _all_of(self, told, place: str) -> int:
        if not told or not all(isinstance(t.many, int) for t in told) or (
                len(told) > 1 and self.together is None):
            raise NotTold(place)
        whole = told[0].many
        for more in told[1:]:
            whole = self.together({"one": whole, "other": more.many})
        return whole

    def _other(self, story, told: Told, who: str) -> int:
        """The heap that «на 6 больше» was told beside: the one named, or the only other one."""
        plain = replace(told, beside=None, than=None, asks=True, many=_ASKED)
        others = {h for t in story if t.thing == told.thing and not t.unit for _, h in t.holders
                  if h != who}
        if told.than is not None:
            others &= {told.than}
        if len(others) != 1:
            raise NotTold(f"|{told.beside}")
        (other,) = others
        return self._heap_asked(story, replace(plain, holders=((told.holders[0][0], other),)))

    def _how_far(self, story, asked: Told) -> int:
        """«На сколько у Лены больше, чем у Кати?»: the same words told the other way round."""
        effect, (_, who) = self.effects.get(f"|{asked.beside}"), asked.holders[0]
        turned = effect and self.turns.solved(effect, "now", "n")
        if not turned:
            raise NotTold(f"|{asked.beside}")
        mine = self._heap_asked(story, replace(asked, beside=None, than=None))
        value = turned({"now": mine, "other": self._other(story, asked, who)})
        if value is None:
            raise NotTold(f"|{asked.beside}")  # it is the other way about
        return value

    def _grown(self, story, who: str, thing: str | None):
        """(the story with what follows from its own amounts told in it, the amounts that used):
        eight notebooks at 45 are 360 paid, and what is paid does to a heap what paying does."""
        story, used = list(story), []
        for formula in self.formulas:
            verb, place, *one_of = formula.out
            if any(one_of) or any(t.verb == verb and t.place == place and t.thing == thing
                                  for t in story):
                continue
            for by in self._matches(formula, story, None):
                sides = {(a, b): t for a, b, t in formula.ties} | {
                    (b, a): (t[1], t[0]) for a, b, t in formula.ties}
                out = name_of(formula.out)
                ties = [(name, x, y) for (a, name), (x, y) in sides.items() if a == out]
                ties += [(b, x, y) if a == out else (a, y, x)
                         for a, b, (x, y) in formula.ties if out in (a, b)]
                things = {_side(by[n], y) for n, x, y in ties if x == "thing"}
                holders = {(x[4:], _side(by[n], y)) for n, x, y in ties if x.startswith("who:")}
                many = formula.tree({n: t.many for n, t in by.items()})
                if things != {thing} or who not in {h for _, h in holders} or many is None:
                    continue
                last = max(by.values(), key=story.index)
                used += by.values()
                story.insert(story.index(last) + 1, Told(
                    verb, tuple(sorted(holders)), thing, many, place, doing=last.doing))
        return tuple(story), used

    def _not_priced(self, story, used, who: str, thing: str | None) -> Told | None:
        """«Купил 8 тетрадей», and what one costs was not told: from formulas it is known that so
        much of some other thing went with it."""
        ways = {eval_name(n)[:2] for f in self.formulas for n in f.tree.names
                if any((e := self.effects.get(f"{f.out[0]}/{p[4:]}")) and e != NOTHING
                       for a, b, t in f.ties for p in t if p.startswith("who:"))}
        return next((t for t in story if t.thing != thing and t not in used and not t.unit
                     # (for tea he paid with no packets of salt)
                     and (t.thing or "").split()[:1] != (thing or "").split()[:1]
                     and (t.verb, t.place) in ways and who in {h for _, h in t.holders} and not any(
                         o.doing == t.doing and o.thing == thing for o in story)), None)

    @staticmethod
    def _through(story, who: str, thing: str | None) -> Told | None:
        """What was told of the asked thing by way of another one in the same hands: a notebook
        costs so much, and he bought eight. His heap may be another for it, and how much is not
        said by any word done to that heap."""
        dealt = {t.thing for t in story if t.thing != thing and t.many is not None and any(
            h == who for _, h in t.holders)}
        return next((t for t in story if t.thing == thing and t.many is not None and (
            t.unit in dealt or dealt & {h for _, h in t.holders})), None)

    def _settled(self, equations, moments) -> dict[str, int]:
        """What the letters are, by what was told of the same heap twice."""
        known: dict[str, int] = {}
        for _ in range(len(equations) + 1):
            for one, other in equations:
                for tree, out in ((one, other), (other, one)):
                    left = {n for n in tree.names if not n.isdigit() and n not in known}
                    if len(left) != 1 or (value := out(known)) is None:
                        continue
                    letter = next(iter(left))
                    turned = self.turns.solved(tree, "\0", letter)
                    if turned is None:
                        continue
                    if (found := turned({**known, "\0": value})) is None or tree(
                            {**known, letter: found}) != value:
                        raise CannotBe(letter)
                    known[letter] = found
        for one, other in equations:
            if {n for t in (one, other) for n in t.names if not n.isdigit()} <= set(known) and (
                    one(known) != other(known)):
                raise CannotBe("told two ways")
        for heap, told in moments:
            if {n for n in heap.names if not n.isdigit()} <= set(known) and heap(known) is None:
                raise CannotBe("nothing left to take", told)
        return known

    @staticmethod
    def _value(tree: Tree, known, what: str) -> int:
        letters = sorted({n for n in tree.names if not n.isdigit() and n not in known})
        said = {tree({**known, **dict(zip(letters, some, strict=True))}) for some in (
            itertools.permutations(_PROBES, len(letters)) if len(letters) <= 3 else ())}
        if len(said) != 1 or letters and None in said:
            raise NotTold(what)  # (of a letter that may be anything, nothing is known to fail)
        value = said.pop()
        if value is None:
            raise CannotBe(what)
        return value

    def _matches(self, formula: Formula, story, asked: Told | None) -> list[dict[str, Told]]:
        """Which amounts of the story stand at the places of a formula, tied as it wants. Where
        several would do for one («80 в час, 3 часа, потом 60 в час, 2 часа»), each goes with the
        one told beside it."""
        told = [t for t in story if isinstance(t.many, int)]
        wanted = asked and name_of(_key(asked))
        names = [n for n in formula.tree.names if n != wanted]
        found = []
        for chosen in itertools.product(*(
                [t for t in told if name_of(_key(t)) == name] for name in names)):
            by = dict(zip(names, chosen, strict=True))
            if asked:
                by[wanted] = asked
            if all(tie in _tie(by[a], by[b]) for a, b, tie in formula.ties if a in by and b in by):
                found.append(by)
        if len(found) < 2 or len(names) != 2:
            return found
        first, second = names
        ones, others = ([t for t in told if any(by[n] is t for by in found)] for n in names)
        if len({t for by in found for t in [by[second]]}) == len(found):
            return found  # one price for several things, or each its own
        order = sorted((story.index(t), t is not None and any(t is o for o in ones))
                       for t in (*ones, *others))
        if len(ones) != len(others) or any(
                a[1] == b[1] for a, b in zip(order[::2], order[1::2], strict=True)):
            return []
        return [by for by in found if ones.index(by[first]) == others.index(by[second])]

    def _by_formula(self, story, asked: Told) -> int:
        found = set()
        wanted = name_of(_key(asked))
        lack = NotTold(wanted)
        for formula in self.formulas:
            out = name_of(formula.out)
            if wanted == out:
                tree = formula.tree
            elif wanted in formula.tree.names:
                tree = self.turns.solved(formula.tree, out, wanted)
            else:
                continue
            if tree is None:
                continue
            turned = replace(formula, tree=tree)
            for name in tree.names:
                if not any(isinstance(t.many, int) and name_of(_key(t)) == name for t in story):
                    lack = NotTold(name)
            matches = self._matches(turned, story, asked)
            for by in matches:
                chosen = by.values()
                if any(t not in chosen and t.thing == asked.thing and {h for _, h in t.holders} & {
                        h for _, h in asked.holders} for t in story):
                    continue  # more is told of the same than the formula knows of
                found.add(tree({n: t.many for n, t in by.items() if n != wanted}))
        if len(found) != 1:
            raise lack
        value = found.pop()
        if value is None:
            raise CannotBe(name_of(_key(asked)))
        return value

    def _by_skeleton(self, story, asked: Told) -> int:
        """The same tree in words it was never told in: «6 рядов по 4 конфеты», «напечатал»."""
        lack = NotTold(name_of(_key(asked)))
        if self.skeleton is None or asked.beside:
            raise lack
        told = [t for t in story if isinstance(t.many, int) and not t.beside]
        rates, counts = [t for t in told if t.unit], [t for t in told if not t.unit]
        if asked.unit:
            pairs = [(c, w) for w in counts if w.thing == asked.thing
                     for c in counts if c.thing == asked.unit]
            tree, names = self.turns.solved(self.skeleton, "out", "rate"), ("count", "out")
        else:
            pairs = [(r, c) for r in rates if r.thing == asked.thing
                     for c in counts if c.thing == r.unit]
            tree, names = self.skeleton, ("rate", "count")
            if not pairs:
                pairs = [(r, w) for r in rates if r.unit == asked.thing
                         for w in counts if w.thing == r.thing]
                tree, names = self.turns.solved(self.skeleton, "out", "count"), ("rate", "out")
        if len(pairs) != 1 or tree is None:
            raise lack
        one, other = pairs[0]
        about = {asked.thing, asked.unit, one.thing, one.unit, other.thing} - {None}
        # («Хлеб стоит 200, молоко 400»: what one of another thing comes to is nothing to this)
        story = [t for t in story if t is one or not one.unit or (t.verb, t.place, t.thing) != (
            one.verb, one.place, one.thing) or (t.unit or next(
                (h for _, h in t.holders), None)) in {None, one.unit}]
        who = {h for _, h in asked.holders}
        if any(t.thing in about and t is not one and t is not other for t in story) or any(
                # whoever does it does it all: another's hours are nothing to his kilometres
                who and (hands := {h for _, h in t.holders}) and not hands & who
                for t in (one, other)):
            raise lack
        # how many one has is not told by what a thing costs, unless all of it is had alike;
        # and three sisters are not each given of what one has
        has = all(t.verb.startswith("быть ") for t in (one, other))
        having = asked.verb.startswith("быть ") or any(
            self._effect(p, asked) in (NOW, START) for p, _ in _places(asked))
        if asked.unit and has or having and not has and one.doing != other.doing:
            raise lack
        given = dict(zip(names, (one.many, other.many), strict=True))
        value = tree(given)
        if value is None and asked.verb in self.most:
            value = tree.nearest(given)
        if value is None:
            raise CannotBe(name_of(_key(asked)))
        return value
