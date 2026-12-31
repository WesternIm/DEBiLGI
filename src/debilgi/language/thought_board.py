"""One board where everyone who looked for an answer puts what they found (``DEBILGI_THOUGHT_BOARD``).

No one takes the turn by being first, and no one is silent because they did not manage the whole:
each puts a piece of what was told, and pieces that lie on one another speak for each other. How far
an agreement can be trusted was counted, by who agrees (``Book.trust``); no one's word is worth more
because of who they are. Nothing on the board is a fact, and none of it goes to memory.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

LIKELY, MAYBE, GUESS = 0.7, 0.4, 0.15  # (each is said with its own word, none as a fact)
LATE = 1.0  # so many seconds are left to it when the time for the whole answer ran out
_SHOWN = 200  # letters of a line, about
LINES = 6  # so many lines are read closely, those that hold most of the question

HEDGES = ("Точно не знаю, догадка:", "Может быть,", "Наверное,")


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
    more: str = ""  # what was told next of the same, where the question asks for more
    reckoned: str = ""  # what comes out of the piece, where that is asked for («61 год»)

    @property
    def told(self) -> str:
        """The line it is from, as it was told, and what goes on from it."""
        return f"{self.source.strip()} {self.more}".strip().rstrip(".!…")

    @property
    def shown(self) -> str:
        """The same, but of a very long line only what stands around the piece."""
        whole, at = self.told, self.source.strip().find(self.text)
        if len(whole) <= _SHOWN or at < 0 or self.more:
            return whole
        first = whole.rfind(" ", 0, max(0, at - _SHOWN // 3)) + 1
        last = whole.find(" ", max(at + len(self.text), first + _SHOWN))
        return ("… " if first else "") + (whole[first:] if last < 0 else whole[
            first:last].rstrip(",;:—- ") + " …")

    @property
    def inside(self) -> str:
        """The piece as it stands inside a line («в 1943 году», where it opened its own), or what
        was reckoned of it."""
        from debilgi.language.rearranged import small_start

        if self.reckoned:
            return self.reckoned
        return small_start(self.text) if self.source.lstrip().startswith(self.text) else self.text

    @property
    def level(self) -> int:
        """How sure it is: 2 likely, 1 may be, 0 only a guess."""
        return (self.trust >= MAYBE) + (self.trust >= LIKELY)

    @property
    def by_itself(self) -> bool:
        """It was reckoned of the whole, and stands in no line."""
        return self.by == ("steps",)

    def said(self) -> str:
        found = f"{HEDGES[self.level]} {self.inside}."
        return found if self.by_itself else f"{found} Ты написал «{self.shown}»."

    def place(self) -> str:
        """Only where it was told of, for no piece of it is to be trusted."""
        return f"Точно не знаю. Может быть, ответ тут: «{self.told}»."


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


def remembered(question: str, lines: Sequence[str], thoughts: Sequence, asks) -> Offer | None:
    """What memory has: of the thoughts kept of these lines, the one with most of those the question
    names, and who or what has the asked place in it. The doing may be called otherwise («основал»,
    «создал»); where it is the same one, memory is sure. Two that fit alike are no answer."""
    from debilgi.language.learnt_reader import near, seen
    from debilgi.language.semantic_graph import read_thoughts

    asked = seen(question)
    whole = [t.focus_role for t in read_thoughts(question, perspective="user") if t.focus_role]
    # (a question not understood whole still shows which place it asks for)
    roles = whole or [p[0] for w, p in zip(asked.low, asked.parts, strict=True)
                      if p and w in asks]
    names = [w for i, w in enumerate(asked.low) if asked.says(i) and w not in asks and (
        len(w) > 3 or w[0].isdigit())]
    if not roles:
        return None

    def named(word):
        return any(near(form, w) for form in (word.surface.casefold(), word.lemma) for w in names)

    found: dict[tuple[int, tuple[int, int]], tuple[float, bool]] = {}
    for thought in thoughts:
        there = [d.argument for d in thought.dependencies if d.role == roles[0]]
        if thought.negated or thought.clause_kind == "question" or len(there) != 1:
            continue
        head = there[0].head
        if not head.surface or head.part_of_speech == "pronoun" or named(head):
            continue
        same = named(thought.predicate)
        worth = same + 0.5 * sum(map(named, there[0].modifiers + there[0].postmodifiers)) + sum(
            named(w) for d in thought.dependencies if d.argument is not there[0]
            for w in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers))
        if worth <= 1:
            continue
        for k, line in enumerate(lines):
            low = seen(line).low
            if head.surface.casefold() in low and (
                    not thought.predicate.surface or thought.predicate.surface.casefold() in low):
                span = seen(line).spans[low.index(head.surface.casefold())]
                found[k, span] = max(found.get((k, span), (0.0, False)), (worth, same))
    best = sorted(found, key=lambda at: -found[at][0])[:2]
    if not best or len(best) > 1 and found[best[0]][0] == found[best[1]][0]:
        return None
    return Offer("memory", *best[0], sure=found[best[0]][1])


def by_the_rules(question: str, lines: Sequence[str], near: int) -> list[Offer]:
    from debilgi.language import pointed

    if (piece := pointed.piece(question, lines[near])) is None:
        return []
    core = max(piece.split(" или "), key=len)
    at = lines[near].casefold().find(core.casefold())
    return [Offer("rules", near, (at, at + len(core)))] if at >= 0 else []


def offers(question: str, lines: Sequence[str], near: int | None = None,
           thoughts: Sequence = ()) -> list[Offer]:
    """What everyone finds in these lines. ``near``: the line the rare words of the question
    point at, where the rules look; ``thoughts``: what memory kept of what was told."""
    from debilgi.language import learnt_reader

    found = [] if near is None else by_the_rules(question, lines, near)
    if (book := learnt_reader.book()) is not None:
        found += [Offer(*one, sure=one[-1] >= book.sure.get(one[0], math.inf))
                  for one in book.offers(question, list(lines))]
        if thoughts and (kept := remembered(question, lines, thoughts, book.asks)) is not None:
            found.append(Offer(kept.by, kept.line, book.edge.grown_from(
                lines[kept.line], kept.span, question), sure=kept.sure))
    return found


@lru_cache(maxsize=1)
def ready() -> bool:
    """The books of the readers are open: the first look of a run takes no longer than the next."""
    look("Где стоит дом?", ["Большой дом стоит на берегу реки."], alone=True)
    return True


def look(question: str, texts: Sequence[str], thoughts: Sequence = (), *,
         alone: bool = False, passed: int = 0) -> Found | None:
    """What was told that answers this, as far as everyone together can say. ``alone``: no one
    else has read these lines, so what is plain in them has not been answered by it yet."""
    from debilgi.config import thought_who_it_is_enabled
    from debilgi.language import learnt_reader, own_task, who_it_is

    if not passed and (asked := own_task.turned_down(question, texts)) is not None:
        # («неправильно»: the same is asked once more, and what was shown is not it)
        other = look(asked[0], own_task.told_only(texts), thoughts, alone=alone, passed=asked[1])
        return other and replace(other, trust=min(max(other.trust, GUESS), MAYBE - .01))
    if (book := learnt_reader.book()) is not None and not book.wants_a_piece(question) and (
            asks := own_task.set_by(question, texts)):
        # (it asks in no word that he was taught to look for: he says to himself what to find)
        texts = own_task.told_only(texts)
        found = [one for ask in asks if (
            one := look(ask, texts, thoughts, alone=alone, passed=passed))]
        return max(found, key=lambda one: one.trust, default=None)
    if not thought_who_it_is_enabled():
        return _looked(question, texts, thoughts, alone=alone, passed=passed)
    found = _looked(first := who_it_is.asked_of(question, texts), texts, thoughts, alone=alone,
                    passed=passed)
    # («на что похожи их кости?»: whose, the penguins' or the birds', is told by what is found)
    second = who_it_is.asked_of(question, texts, other=True) if first != question else first
    if second in (question, first) or found is not None and (
            found.trust >= LIKELY or _names_what(second, question, found.text)):
        return found
    other = _looked(second, texts, thoughts, alone=alone, passed=passed)
    return other if other is not None and (
        found is None or other.trust > found.trust) else found


def _names_what(second: str, question: str, found: str) -> bool:
    """Whoever is found to be the answer is not the one asked about: «их кости похожи на кости
    млекопитающих» is not said of the mammals."""
    said, answer = question.casefold().split(), found.casefold().split()
    return any(word.strip("?!.,") in {one.strip("?!.,«»()") for one in answer}
               for word in second.casefold().split() if word not in said)


def _looked(question: str, texts: Sequence[str], thoughts: Sequence, *,
            alone: bool, passed: int = 0) -> Found | None:
    """What answers a question that has no «он» left open in it."""
    from debilgi.config import thought_steps_enabled
    from debilgi.reckoning import by_steps

    if not (thought_steps_enabled() and by_steps.is_task(question, texts)):
        return _read_off(question, texts, thoughts, alone=alone, passed=passed)
    # (what is to be reckoned stands in no line. But «сколько весила бомба?» may be taken for a sum
    # where the answer is told; then the reader is sure of it, as of a real sum he hardly ever is)
    got = by_steps.answered(question, texts)
    told = _read_off(question, texts, thoughts, alone=True, passed=passed)
    if told is not None and told.trust >= max(MAYBE, got.trust if got else 0.0):
        return told
    return got and Found(0, question, got.text, got.trust, ("steps",), reckoned=got.text)


def _read_off(question: str, texts: Sequence[str], thoughts: Sequence, *,
              alone: bool, passed: int = 0) -> Found | None:
    """The answer as it stands in the lines."""
    from debilgi.language import learnt_reader, pointed
    from debilgi.language.semantic_graph import read_thoughts

    book = learnt_reader.book()
    if book is None:
        return None
    if not book.wants_a_piece(question):
        return _yes_or_no(question, texts, book)
    if (both := _asked_twice(question, texts)) is not None:
        return both
    told = [one for one in pointed.lines_of(texts, question) if not book.asks_unmarked(one)]
    named = _named(texts)
    lines = [named[one][0] if one in named else one for one in told]
    marks = pointed.marks(question, lines, least=1)  # («Что такое неф?»)
    if not marks:
        return None  # it was not told of
    # (in the order they were told, for one may go on from another)
    near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:LINES])
    some = [lines[i] for i in near]
    first = near.index(marks.index(max(marks)))
    found = fitting(question, some, [marks[i] for i in near], first, book, passed)
    if found is None or thoughts:
        by_word = settle(offers(question, some, first, thoughts), some, book.trust)
        if found is None or by_word is not None and "memory" in by_word.by and (
                by_word.trust > found.trust):
            found = by_word
    # a short line understood whole has answered already with all it says, if the question was too
    if not alone and found is not None and len(pointed.words_of(some[found.line])) < pointed.LONG and (
            pointed.understood(some[found.line])) and any(
            t.clause_kind == "question" for t in read_thoughts(question, perspective="user")):
        return None
    if found is not None and book.asks_for_more(question):
        found = replace(found, more=goes_on(found.source, texts))
    if found is not None:
        from debilgi.reckoning import how_long

        if (long := how_long.told_by(question, found.text, found.source)) is not None:
            # (two dates where a length is asked for: 69 of 77 such were right, however unsure the piece)
            found = replace(found, reckoned=long, trust=max(found.trust, GUESS))
        # (what he shows is the line as it was written; a name he put there himself is no surer
        # than who it is)
        line = told[near[found.line]]
        found = replace(found, source=line, trust=found.trust if found.text in line or (
            line not in named) else found.trust * named[line][1])
    return found


def _named(texts: Sequence[str]) -> dict[str, tuple[str, float]]:
    """A line that only points at someone → the same with the name put there, where he is sure
    enough who it is, and how sure: «Кто выписал таблетки?» is asked of a name, not of «она»."""
    from debilgi.config import thought_who_it_is_enabled
    from debilgi.language import who_it_is

    return {line: (said, min(one.trust for one in put)) for text in texts
            for line, said, put in who_it_is.with_the_names(text, LIKELY)
            } if thought_who_it_is_enabled() else {}


def _asked_twice(question: str, texts: Sequence[str]) -> Found | None:
    """«На сколько Волга длиннее Днепра?»: he asks himself of each, and reckons."""
    from debilgi.reckoning import twice

    seen: list[Found] = []

    def read(half: str):
        found = look(half, texts, alone=True)
        if found is None or found.trust < GUESS:
            return None
        seen.append(found)
        return twice.with_its_unit(found.text, found.source), found.trust

    got = twice.answered(question, texts, read)
    return replace(seen[0], reckoned=got[0], trust=got[1]) if got else None


def _yes_or_no(question: str, texts: Sequence[str], book) -> Found | None:
    from debilgi.language import pointed, yes_or_no

    if not yes_or_no.asked_of(question)[0]:
        return None
    lines = [one for one in pointed.lines_of(texts, question) if not book.asks_unmarked(one)]
    if (said := yes_or_no.answered(question, lines)) is None:
        return None
    return Found(said.line, lines[said.line], lines[said.line], said.trust, ("yes or no",),
                 reckoned=said.text)


def fitting(question: str, lines: Sequence[str], told: Sequence[float], first: int,
            book, passed: int = 0) -> Found | None:
    """The piece that, tried on the question whole, fits it best (``whole_piece``)."""
    from debilgi.language import whole_piece
    from debilgi.language.learnt_reader import seen

    if not book.whole:
        return None
    ruled = [(o.line, *o.span) for o in by_the_rules(question, lines, first)]
    best = whole_piece.chosen(whole_piece.cut(
        seen(question), [seen(line) for line in lines], told, book.readers, book.edge, ruled), book, passed)
    if best is None:
        return None
    (at, a, b), trust = best
    return Found(at, lines[at], lines[at][a:b], trust, ("whole",))


def goes_on(line: str, texts: Sequence[str]) -> str:
    """The sentence told right after this one, if it is of something named in it."""
    from debilgi.language import pointed
    from debilgi.language.unread_parts import sentences_of

    for text in texts:
        told = sentences_of(text)
        if line in told[:-1]:
            after = told[told.index(line) + 1]
            return after if "?" not in after and pointed.starts_of(line) & (
                pointed.starts_of(after)) else ""
    return ""


__all__ = ["Found", "Offer", "agreed", "goes_on", "look", "offers", "remembered", "settle", "spoken", "trusted", "who"]
