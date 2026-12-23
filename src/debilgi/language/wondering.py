"""What there is to ask about what was just told (``DEBILGI_THOUGHT_WONDER``).

Someone says «Я учусь». The agent holds the thought, and the thought has empty places: where,
at what, since when. Which of them people do ask about is learned from people: for every doing
they were heard asking about, the places they asked for and the very word they asked with («Где
ты учишься?»), and for every thing, how often they ask which one it is («Какую музыку?»). The
agent asks for a place people ask for and this thought leaves empty. No question is written down
here and no word is named: a doing people were not heard asking about raises no question.

What is empty is learned too, from what people tell with each doing. Two places never told
together are one place said two ways («люблю чай», «люблю читать»), so one of them fills the
other. A place nearly always told is not unknown when it is missing: it was named a line before
(«Я тоже люблю»). And a place nobody ever tells is no gap («как ты думаешь?»).

What is asked is a thought (the same doing, the person told of, the asked word in its place), so
it is said by the same mouth as everything else and read back by the same ear.

The counts live in a book beside the other learned files (``book.asks.json``, made by
``scripts/offline/asks_book.py``): lemmas and numbers, no lines and no people.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

MIN_ASKED = 5  # so many different talks before a question is people's and not one person's
MIN_SHARE = 0.08  # of all that people ask with a doing, before one place is what they ask for
MOSTLY_TOLD = 0.5  # told more often than this, a missing place was named before
HARDLY_TOLD = 0.02  # told less often than this, a place is not one people fill
TOGETHER = 0.1  # of what chance would give: told together less than this, two are one place
_WHICH = "which"
# places that say how a doing goes, not who or what takes part in it: a question can be asked
# without them («Что ты готовишь?» of «я хорошо готовлю»)
_HOW = frozenset({"manner", "degree", "frequency"})


@dataclass(frozen=True)
class Asked:
    """One way people ask with a doing: the asked place, its word, and in how many talks."""

    role: str
    word: tuple  # (lemma, surface, part of speech, features)
    preposition: str | None
    case: str | None
    talks: int


@dataclass(frozen=True)
class AskedBook:
    """doing → what is asked with it; thing → in how many talks people asked which one it is;
    what people tell with each doing."""

    doings: dict = field(default_factory=dict)
    things: dict = field(default_factory=dict)
    told: dict = field(default_factory=dict)  # doing → {"": times told, place: …, "a|b": …}
    lines: int = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "doings": {doing: [[a.role, list(a.word), a.preposition, a.case, a.talks]
                               for a in asked] for doing, asked in self.doings.items()},
            "things": self.things, "told": self.told, "lines": self.lines,
        }, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> AskedBook:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({doing: tuple(Asked(
            role, (word[0], word[1], word[2], tuple(tuple(f) for f in word[3])),
            preposition, case, talks) for role, word, preposition, case, talks in asked)
            for doing, asked in data["doings"].items()},
            data["things"], data["told"], data["lines"])

    def told_with(self, doing: str, place: str, other: str = "") -> int:
        pair = "|".join(sorted((place, other))) if other else place
        return self.told.get(doing, {}).get(pair, 0)

    def fills(self, doing: str, told: str, place: str) -> bool:
        """Whether what was told in the place ``told`` is what the asked ``place`` is for."""
        if told == place:
            return True
        times, one, two = (self.told_with(doing, p) for p in ("", told, place))
        chance = one * two / times if times else 0.0
        return chance >= 1.0 and self.told_with(doing, told, place) < TOGETHER * chance

    def left_empty(self, doing: str, place: str) -> bool:
        """Whether people fill this place, and yet leave it empty often enough for its being
        empty to mean that it was not told."""
        times = self.told_with(doing, "")
        return bool(times) and HARDLY_TOLD <= self.told_with(doing, place) / times <= MOSTLY_TOLD


def _asks(thought):
    """(doing, the asked place) of a question about a person, or None."""
    if thought.clause_kind != "question" or thought.focus_role is None or thought.negated:
        return None
    return next((d for d in thought.dependencies if d.role == thought.focus_role), None)


def asked_of(line: str, thoughts: Iterable) -> tuple[list, list, list]:
    """What one line asks and tells: ((doing, place key), …), (thing asked which, …),
    ((doing, places told), …)."""
    doings, things, told = [], [], []
    thoughts = tuple(thoughts)
    for thought in thoughts:
        doing = thought.predicate.lemma
        if thought.clause_kind == "statement" and thought.predicate_class == "lexical":
            told.append((doing, tuple(sorted({
                d.role for d in thought.dependencies if d.role != "subject"}))))
        place = _asks(thought)
        if place is None or len(thoughts) > 1 or _aside(line, thought):
            continue
        head = place.argument.head
        which = [m for m in place.argument.modifiers if _asking(m)]
        if head.part_of_speech == "noun" and which:
            things.append(head.lemma)
            doings.append((doing, (_WHICH, (which[0].lemma, "", "adjective", ()), None, None)))
        elif head.part_of_speech != "noun" and thought.predicate_class == "lexical":
            doings.append((doing, (
                place.role, (head.lemma, head.surface.casefold(), head.part_of_speech,
                             tuple(head.features)),
                place.argument.preposition, place.argument.grammatical_case)))
        elif thought.predicate_class == "copular" and head.part_of_speech == "adjective":
            subject = next((d.argument.head for d in thought.dependencies
                            if d.role == "subject"), None)
            if subject is not None and subject.part_of_speech == "noun":
                things.append(subject.lemma)
    return doings, things, told


def _aside(line: str, thought) -> bool:
    """A question put into a line that goes on to ask something else («как ты думаешь, это
    правда?») asks nothing by itself: more of the line lies outside it than in it."""
    from debilgi.language.tokenizer import tokenize

    said = sum(1 + len(d.argument.modifiers) + len(d.argument.postmodifiers)
               + bool(d.argument.preposition) for d in thought.dependencies) + 1
    return sum(w[:1].isalnum() for w in tokenize(line)) > 2 * said


def _asking(word) -> bool:
    from debilgi.language.grammar import role

    return "question" in {role(word.surface), role(word.lemma)}


def places_told(places: tuple[str, ...]) -> list[str]:
    """What one telling adds: that it was told, each place it filled, each two together."""
    return ["", *places, *(f"{a}|{b}" for a, b in combinations(places, 2))]


def build(talks: Iterable[Iterable[tuple[list, list, list]]]) -> AskedBook:
    """``talks``: for each talk, ``asked_of`` of each of its lines."""
    asked: dict[str, Counter] = defaultdict(Counter)
    things: Counter = Counter()
    told: dict[str, Counter] = defaultdict(Counter)
    lines = 0
    for talk in talks:
        here_doings, here_things = set(), set()
        for doings, line_things, line_told in talk:
            lines += 1
            here_doings.update(doings)
            here_things.update(line_things)
            for doing, places in line_told:
                told[doing].update(places_told(places))
        for doing, place in here_doings:
            asked[doing][place] += 1
        things.update(here_things)
    kept = {}
    for doing, places in asked.items():
        ways = tuple(Asked(role, word, preposition, case, n)
                     for (role, word, preposition, case), n in places.most_common()
                     if n >= MIN_ASKED)
        if ways:
            kept[doing] = ways
    return AskedBook(kept, {t: n for t, n in things.items() if n >= MIN_ASKED},
                     {d: dict(told[d]) for d in kept if d in told}, lines)


def book_path() -> Path:
    from debilgi.language.distributional import artifact_dir

    return artifact_dir() / "book.asks.json"


@lru_cache(maxsize=2)
def _loaded(path: str, stamp: int) -> AskedBook | None:
    try:
        return AskedBook.load(Path(path))
    except (OSError, ValueError, KeyError):
        return None


def heard_asking() -> AskedBook | None:
    """The book, while ``DEBILGI_THOUGHT_WONDER`` is on and there is one."""
    from debilgi.config import thought_wonder_enabled

    if not thought_wonder_enabled():
        return None
    path = book_path()
    try:
        book = _loaded(str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    from debilgi.language.own_talk import over

    return book if book is None else over(book, _with)


def _with(book: AskedBook, own) -> AskedBook:
    """The book with what the people of a server ask about besides."""
    if not own.doings and not own.things:
        return book
    doings = {doing: {(a.role, a.word, a.preposition, a.case): a.talks for a in asked}
              for doing, asked in book.doings.items()}
    for doing, ways in own.doings.items():
        here = doings.setdefault(doing, {})
        for place, times in ways:
            role, word, preposition, case = json.loads(place)
            at = (role, (*word[:3], tuple(tuple(f) for f in word[3])), preposition, case)
            here[at] = here.get(at, 0) + times
    told = {doing: dict(had) for doing, had in book.told.items()}
    for doing, more in own.told.items():
        told[doing] = dict(Counter(told.get(doing, {})) + Counter(more))
    return AskedBook({doing: tuple(Asked(*at, n) for at, n in sorted(
        ways.items(), key=lambda item: -item[1])) for doing, ways in doings.items()},
        dict(Counter(book.things) + Counter(own.things)), told, book.lines)


def wonders(thought, book: AskedBook) -> tuple:
    """(the question as a thought, how much of what people ask with this doing it is), the most
    asked first. ``thought``: what a person told, in the agent's view («ты учишься»)."""
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    if (thought.clause_kind != "statement" or thought.negated
            or thought.predicate_class != "lexical"):
        return ()
    doing = thought.predicate.lemma
    asked = book.doings.get(doing, ())
    told = {d.role for d in thought.dependencies}
    subject = tuple(d for d in thought.dependencies if d.role == "subject")
    if not asked or not subject or told & {"unread", "condition", "content"}:
        return ()
    everything = sum(a.talks for a in asked)
    needed = {place for place in book.told.get(doing, {}) if place and "|" not in place
              and place not in _HOW
              and book.told_with(doing, place) > MOSTLY_TOLD * book.told_with(doing, "")}
    result = []
    for way in asked:
        share = way.talks / everything
        if share < MIN_SHARE:
            continue
        if way.role == _WHICH:
            thing = next((d for d in thought.dependencies
                          if d.role != "subject" and d.argument.head.part_of_speech == "noun"
                          and not d.argument.modifiers and not d.argument.postmodifiers
                          and book.things.get(d.argument.head.lemma)), None)
            if thing is None:
                continue
            lemma = way.word[0]
            agreeing = tuple(f for f in thing.argument.head.features if f[0] in {
                "animacy", "case", "gender", "number"})
            place = replace(thing, argument=replace(thing.argument, modifiers=(
                ConceptLexeme(lemma, lemma, "adjective", agreeing),)))
            question = (*subject, place)
        elif not book.left_empty(doing, way.role) or any(
                book.fills(doing, role, way.role) for role in told):
            continue
        else:
            lemma, surface, part, features = way.word
            place = SemanticDependency(way.role, ConceptArgument(
                ConceptLexeme(lemma, surface, part, features),
                preposition=way.preposition, grammatical_case=way.case))
            kept = tuple(d for d in thought.dependencies if d.role in needed)
            if {d.role for d in kept} < needed:
                continue  # «Как ты проводишь?» says nothing without what is nearly always told
            question = (*subject, *kept, place)
        result.append((replace(
            thought, dependencies=question, clause_kind="question", focus_role=place.role,
            evidence=(f"wonder:{share:.3f}",)), share))
    return tuple(sorted(result, key=lambda pair: -pair[1]))
