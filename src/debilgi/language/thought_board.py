"""One board where everyone who looked for an answer puts what they found (``DEBILGI_THOUGHT_BOARD``).

No one takes the turn by being first, and no one is silent because they did not manage the whole:
each puts a piece of what was told, and pieces that lie on one another speak for each other. How far
an agreement can be trusted was counted, by who agrees (``Book.trust``); no one's word is worth more
because of who they are. Nothing on the board is a fact, and none of it goes to memory.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

LIKELY, MAYBE = 0.75, 0.5
LATE = 1.0  # so many seconds are left to it when the time for the whole answer ran out
LINES = 6  # so many lines are read closely, those that hold most of the question


@dataclass(frozen=True, slots=True)
class Offer:
    by: str
    line: int
    span: tuple[int, int]
    ahead: float = 0.0
    sure: bool = False  # surer than this one mostly is

    def meets(self, other: Offer) -> bool:
        return self.line == other.line and self.span[0] < other.span[1] and (
            other.span[0] < self.span[1])


@dataclass(frozen=True, slots=True)
class Found:
    line: int
    source: str
    text: str
    trust: float
    by: tuple[str, ...]

    def said(self) -> str:
        return (f"{'Наверное' if self.trust >= LIKELY else 'Может быть'}, {self.text}. "
                f"Ты написал «{self.source.strip().rstrip('.!…')}».")


def who(offers: Sequence[Offer]) -> str:
    """The names of those who agree, a sure one marked."""
    return "+".join(sorted(o.by + ("!" if o.sure else "") for o in offers))


def agreed(offers: Sequence[Offer]) -> list[list[Offer]]:
    """The offers, by what they agree on; one who agrees with two stands with both."""
    groups: list[list[Offer]] = []
    for offer in offers:
        group = [o for o in offers if o is offer or offer.meets(o)]
        if group not in groups:
            groups.append(group)
    return groups


def trusted(name: str, trust: Mapping[str, tuple[int, int]]) -> float:
    """How often such an agreement was right; an unheard one is worth what its best known part is."""
    if name in trust:
        right, of = trust[name]
        return (right + 1) / (of + 2)
    said = set(name.split("+"))
    said |= {one.rstrip("!") for one in said}
    return max(((right + 1) / (of + 2) for known, (right, of) in trust.items()
                if set(known.split("+")) < said), default=0.0)


def spoken(group: Sequence[Offer]) -> Offer:
    """Whose piece is said of those that agree."""
    return min(group, key=lambda o: (o.by != "rules", -o.ahead))


def settle(offers: Sequence[Offer], lines: Sequence[str], trust) -> Found | None:
    """What stands best on the board. Of the pieces that agree, the one cut by the rules is said,
    for they cut the most exactly, or else that of the surest reader."""
    best = None
    for group in agreed(offers):
        worth = trusted(who(group), trust)
        if best is None or worth > best[0]:
            best = worth, group
    if best is None:
        return None
    worth, group = best
    said = spoken(group)
    a, b = said.span
    return Found(said.line, lines[said.line], lines[said.line][a:b], worth, tuple(sorted({o.by for o in group})))


def offers(question: str, lines: Sequence[str], near: int | None = None) -> list[Offer]:
    """What everyone finds in these lines. ``near``: the line the rare words of the question
    point at, where the rules look."""
    from debilgi.language import learnt_reader, pointed

    found = []
    if near is not None and (piece := pointed.piece(question, lines[near])) is not None:
        core = max(piece.split(" или "), key=len)
        at = lines[near].casefold().find(core.casefold())
        if at >= 0:
            found.append(Offer("rules", near, (at, at + len(core))))
    if (book := learnt_reader.book()) is not None:
        found += [Offer(*one, sure=one[-1] >= book.sure.get(one[0], math.inf))
                  for one in book.offers(question, list(lines))]
    return found


def look(question: str, texts: Sequence[str]) -> Found | None:
    """What was told that answers this, as far as everyone together can say."""
    from debilgi.language import learnt_reader, pointed

    book = learnt_reader.book()
    if book is None or not book.wants_a_piece(question):
        return None
    lines = pointed.lines_of(texts)
    marks = pointed.marks(question, lines)
    if not marks or max(marks) < pointed.MAYBE_COVER:
        return None  # it was not told of
    # (in the order they were told, for one may go on from another)
    near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:LINES])
    some = [lines[i] for i in near]
    found = settle(offers(question, some, near.index(marks.index(max(marks)))), some, book.trust)
    # a short line understood whole has answered already with all it says
    return found if found is not None and not (
        len(pointed.words_of(some[found.line])) < pointed.LONG
        and pointed.understood(some[found.line])) else None


__all__ = ["Found", "Offer", "agreed", "look", "offers", "settle", "spoken", "trusted", "who"]
