"""Heaps told of in words: «У Пети было 5 яблок. Петя отдал 2 яблока. Сколько осталось?»

The line is read by the same mind as any other; here its thoughts become heaps. A heap is of
someone's things, and what a word does to it («отдать» to the one who does it, to the one it is
done for) is found from told cases, as one of the ways of ``heaps``: no word and no sort of sum is
known beforehand. A heap nobody told the size of is a letter, so that a story told from its end
is an equation («отдал 2, осталось 3»), and it is turned round like any formula.

What no single heap holds (a price, a speed, two heaps together) is found as a dependence between
the amounts of a story (``Formula``): which of them, and tied by what. It too is turned round.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace

from debilgi.reckoning.heaps import Tree, Turns, find, trees, unlike

NOW, START, NOTHING = "now", "start", "nothing"
_ASKED = "?"
_PROBES = (211, 340, 517)  # what a letter may be, to see whether anything hangs on it


class NotTold(Exception):
    """Something the answer hangs on was not told; the message says what."""


class CannotBe(Exception):
    """The story cannot be: something was taken that was not there. ``told``: by which doing."""

    def __init__(self, what: str, told: Told | None = None) -> None:
        super().__init__(what)
        self.told = told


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


def _places(told: Told):
    return [(f"{told.verb}/{place}", who) for place, who in told.holders]


# what a word does to a heap: it says how many are there now or were at the start, changes them by
# a tree of «had» and «n», or does nothing to them
Effect = str | Tree
_EFFECTS: tuple[Effect, ...] = (NOW, START, NOTHING, *unlike(trees(("had", "n"), 2)))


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


@dataclass
class Stories:
    effects: dict[str, Effect] = field(default_factory=dict)
    formulas: list[Formula] = field(default_factory=list)
    together: Tree | None = None
    turns: Turns = field(default_factory=Turns)

    # learning

    @classmethod
    def learn(cls, cases) -> Stories:
        """``cases``: (the story as ``Told``s, the question as one, the answer)."""
        self = cls()
        self.add(cases)
        return self

    def add(self, cases) -> None:
        """More cases: words not known yet get their meaning, those known keep theirs."""
        cases = [(tuple(story), asked, answer) for story, asked, answer in cases]
        single = [c for c in cases if len({who for _, who in c[1].holders}) == 1]
        self._learn_effects(single)
        rest = [c for c in single if not self._comes_out(c)]
        self._learn_formulas(rest)
        pairs = [c for c in cases if c not in single and len(c[1].holders) == 2]
        if pairs:
            self.together = find([({"one": a, "other": b}, answer) for story, asked, answer in pairs
                                  for a, b in [[self._heap_asked(story, replace(
                                      asked, holders=(h,))) for h in asked.holders]]], 2)

    def _comes_out(self, case) -> bool:
        story, asked, answer = case
        try:
            return self._heap_asked(story, asked) == answer
        except (NotTold, CannotBe):
            return False

    def _learn_effects(self, cases) -> None:
        """Each word its effect, so that every case comes out. A word for which more than one
        would do stays unknown; a case no effects fit is of another sort and left out."""
        open_ = []
        for story, asked, answer in cases:
            who, thing = asked.holders[0][1], asked.thing
            words = {place for t in (*story, asked) for place, h in _places(t)
                     if h == who and t.thing == thing and place not in self.effects}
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
                   if h == c[1].holders[0][1] and t.thing == c[1].thing} & set(words), c)
                 for c in cases]
        words = sorted(words, key=lambda w: -sum(w in n for n, _ in needs))
        found: list[dict[str, Effect]] = [{}]
        done: set = set()
        for word in words:
            done.add(word)
            ready = [c for n, c in needs if word in n and n <= done]
            grown = []
            for so_far in found:
                for effect in _EFFECTS:
                    tried = {**so_far, word: effect}
                    trial = Stories({**self.effects, **tried}, turns=self.turns)
                    if all(trial._comes_out(c) for c in ready):
                        grown.append(tried)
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

    # answering

    def answer(self, story, asked: Told) -> int:
        story = tuple(story)
        if len(asked.holders) == 2 and self.together is not None:
            one, other = (self._heap_asked(story, replace(asked, holders=(h,)))
                          for h in asked.holders)
            return self.together({"one": one, "other": other})
        missing: list[NotTold] = []
        if asked.holders:
            try:
                return self._heap_asked(story, asked)
            except NotTold as lack:
                missing.append(lack)
        try:
            return self._by_formula(story, asked)
        except NotTold as lack:
            raise (missing or [lack])[0] from None

    def _effect(self, place: str, told: Told) -> Effect | None:
        """What a word does to the heap of whoever stands at that place. How many there are is
        said the same way of anyone who has them («у Пети», «в классе»)."""
        if place in self.effects or len(told.holders) != 1:
            return self.effects.get(place)
        said = {e for p, e in self.effects.items()
                if p.split("/")[0] == told.verb and e in (NOW, START)}
        return said.pop() if len(said) == 1 else None

    def _heap_asked(self, story, asked: Told) -> int:
        place, who = _places(asked)[0]
        effect = self._effect(place, asked)
        if effect is None or effect == NOTHING:
            raise NotTold(place)
        start = Tree("start")
        now, letters, equations = start, itertools.count(), []
        moments = [(start, None)]
        touched, changes = False, []  # (where in what doing, how many)
        for told in story:
            if told.thing is None and told.many is not None:
                raise NotTold(told.verb)  # so many of what?
            if told.thing != asked.thing:
                continue
            if told.each is None and (not told.holders or _ASKED in {h for _, h in told.holders}):
                raise NotTold(f"{told.verb}: {told.thing}")  # whose they are was not said
            for where, holder in _places(told):
                if holder != who:
                    continue
                does = self._effect(where, told)
                if does is None:
                    raise NotTold(where)
                if does == NOTHING:
                    continue
                touched = True
                many = Tree(str(told.many)) if isinstance(told.many, int) else Tree(
                    f"x{next(letters)}")
                if does == NOW:
                    equations.append((now, many))
                    now = many
                elif does == START:
                    equations.append((start, many))
                else:
                    now = does.with_names({"had": now, "n": many})
                    changes.append((where, many))
                moments.append((now, told))
        if not touched:
            raise NotTold(f"{who}: {asked.thing}")
        other = self._through(story, who, asked.thing) if effect != START else None
        if other is not None:
            raise NotTold(f"{other.verb}: {other.thing}")
        known = self._settled(equations, moments)
        if effect == NOW:
            wanted = now
        elif effect == START:
            wanted = start
        elif told_so := [many for where, many in changes if where == place]:
            # («сколько нашёл?»): as many as was told of that very doing
            if len(told_so) > 2 or len(told_so) == 2 and self.together is None:
                raise NotTold(place)
            wanted = told_so[0] if len(told_so) == 1 else self.together.with_names(
                dict(zip(("one", "other"), told_so, strict=True)))
        else:  # how many it was, by what it did to the heap
            if len(changes) > 1:
                raise NotTold(place)  # which of them did how much is not told
            turned = self.turns.solved(effect, "now", "n")
            if turned is None:
                raise NotTold(place)
            wanted = turned.with_names({"now": now, "had": start})
        return self._value(wanted, known, f"{who}: {asked.thing}")

    @staticmethod
    def _through(story, who: str, thing: str | None) -> Told | None:
        """What was told of the asked thing by way of another one in the same hands: a notebook
        costs so much, and he bought eight. His heap may be another for it, and how much is not
        said by any word done to that heap."""
        dealt = {t.thing for t in story if t.thing != thing and t.many is not None and any(
            h == who for _, h in t.holders)}
        return next((t for t in story if t.thing == thing and t.many is not None and (
            t.each in dealt or dealt & {h for _, h in t.holders})), None)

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

    def _by_formula(self, story, asked: Told) -> int:
        told = [t for t in story if isinstance(t.many, int)]
        found = set()
        lack = NotTold(name_of(_key(asked)))
        for formula in self.formulas:
            out, wanted = name_of(formula.out), name_of(_key(asked))
            if wanted == out:
                tree = formula.tree
            elif wanted in formula.tree.names:
                tree = self.turns.solved(formula.tree, out, wanted)
            else:
                continue
            if tree is None:
                continue
            options = [[t for t in told if name_of(_key(t)) == name] for name in tree.names]
            for name, some in zip(tree.names, options, strict=True):
                if not some:
                    lack = NotTold(name)
            for chosen in itertools.product(*options):
                by = dict(zip(tree.names, chosen, strict=True)) | {wanted: asked}
                if any(t not in chosen and t.thing == asked.thing and {h for _, h in t.holders} & {
                        h for _, h in asked.holders} for t in story):
                    continue  # more is told of the same than the formula knows of
                if all(tie in _tie(by[a], by[b]) for a, b, tie in formula.ties):
                    found.add(tree({n: t.many for n, t in by.items() if n != wanted}))
        if len(found) != 1:
            raise lack
        value = found.pop()
        if value is None:
            raise CannotBe(name_of(_key(asked)))
        return value
