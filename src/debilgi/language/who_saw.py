"""What another one knows (``DEBILGI_THOUGHT_OTHERS``): who saw what, and so where they will look.

A story is lived through once for how things are (``aftermath``) and once more for each one asked
about, with only what they were there for. «Салли положила мяч в корзину. Салли ушла. Энн
переложила мяч в коробку.»: for Sally the ball is in the basket still. There is no other picture of
a mind here than that: what one did, saw and was told.

One is there while in the same place as whoever does it. After which doings one sees nothing and
after which one sees again, by which words another is told or did see it, and which questions ask of
what one has in mind and not of how it is, is found from a lesson of small stories and what was
right in them. With no lesson nothing is said.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language import aftermath, purpose, thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

ENV_LESSON = "DEBILGI_WHO_SAW_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_ALL_WAYS = 3  # by so many different words, and never otherwise: the way of saying it does it
_SUPPOSED = ("supposed", "true")
_ACTS = frozenset({"subject", "indirect_object"})  # whoever is in it is there


@dataclass(frozen=True)
class Lesson:
    """What the small stories showed of words. ``off``, ``on``: doings after which one does not
    see, or does again; ``tells``: words by which one gets to know; ``sees``: words of whether one
    knew of what was just told; ``minds``: words that ask of what one has in mind (``picture``) or
    of whether that is so (``knowledge``)."""

    off: frozenset[str] = frozenset()
    on: frozenset[str] = frozenset()
    tells: frozenset[str] = frozenset()
    sees: frozenset[str] = frozenset()
    minds: tuple[tuple[str, str], ...] = ()
    telling: bool = False  # «… Оле, что …» told her by every word it was met with

    def told(self, line: Line) -> bool:
        return not line.denied and (bool(set(line.verbs) & self.tells)
                                    or self.telling and line.another)


@dataclass(frozen=True)
class Line:
    """One sentence of a story: what it tells, whom something was told, or who knew of it."""

    thoughts: tuple[ClauseThought, ...] = ()
    names: tuple[str, ...] = ()              # the words it was said in
    verbs: tuple[str, ...] = ()
    to: tuple[str, ...] = ()                 # whoever may have got to know …
    content: tuple[ClauseThought, ...] = ()  # … this
    of_it: str | None = None                 # «этого не видела»: the word for having seen
    denied: bool = False
    another: bool = False                    # («Петя … Оле, что …»: by someone else)
    said: str = ""
    about: frozenset[str] = frozenset()      # «не видела, куда Глеб положил деньги»: of which line


@dataclass(frozen=True)
class Asked:
    who: str
    thing: str
    verb: str
    place: ClauseThought | None = None  # «…, что мяч в коробке?»
    where: bool = False                 # asks for the place itself
    said: tuple[str, str] = field(default=("", ""), compare=False)  # how to answer: before, after
    event: frozenset[str] = frozenset()  # «…, как Энн переложила мяч?»: the words of a line


# --- reading ----------------------------------------------------------------------------------


def _read(text: str) -> tuple[ClauseThought, ...]:
    from debilgi.language.semantic_graph import read_thoughts

    return read_thoughts(text, perspective="other")


def _nouns(word: str) -> frozenset[str]:
    """What a word may be a form of: «Маше», «Маша» are of one name."""
    return frozenset(r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())
                     if r.part_of_speech in {"noun", "pronoun"}) | {word.casefold()}


def _same(one: str, other: str) -> bool:
    return bool(_nouns(one) & _nouns(other))


def _verbs(words: Iterable[str]) -> tuple[str, ...]:
    reads = (DEFAULT_MORPHOLOGY.best(w.casefold()) for w in words)
    return tuple(r.lemma for r in reads if r is not None and r.part_of_speech == "verb")


@lru_cache(maxsize=2048)
def _line(sentence: str) -> Line:
    return replace(_as_line(sentence.strip()), said=sentence.strip(" .!…"))


def _as_line(said: str) -> Line:
    words = tuple(_WORD.findall(said))
    verbs = _verbs(words)
    lemmas = {r.lemma for w in words for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold())[:1]}
    if (parts := re.fullmatch(r"(.+?),\s+что\s+(.+?)[.!]*", said)) is not None:
        first, content = parts.groups()
        told = tuple(t for t in _read(f"{content[:1].upper()}{content[1:]}.")
                     if t.clause_kind == "statement")
        if told:
            to, another = _told_to(first)
            return Line((), words, _verbs(_WORD.findall(first)), to, told, another=another,
                        denied=any(w.casefold() == "не" for w in _WORD.findall(first)))
    if of_it := _of_the_told(said):
        return of_it
    if verbs and lemmas & {"это", "этот"} and len(words) <= 7:
        names = tuple(filter(_one_of_people, words))
        return Line((), names, verbs, of_it=verbs[-1],
                    denied=any(w.casefold() == "не" for w in words))
    return Line(_read(said), words, verbs)


_SEEN_WHERE = re.compile(r"(.+?),\s+(?:куда|где|как|откуда)\s+(.+?)[.!…]*", re.IGNORECASE)


_SEEN_HOW = re.compile(r".+?,\s+как\s+(.+?)[.!…]*", re.IGNORECASE)


def _of_the_told(said: str) -> Line | None:
    """«Мария вышла и не видела»: what it was, was told just before, for one can not see nothing;
    «Вера не видела, куда Глеб положил деньги»: that is said here."""
    clause, about = said, frozenset()
    if (parts := _SEEN_WHERE.fullmatch(said)) is not None:
        clause, about = parts[1], _lemmas(parts[2])
    words = tuple(_WORD.findall(clause))
    if not words or words[-1].casefold() in {"это", "этого"}:
        return None
    last = DEFAULT_MORPHOLOGY.best(words[-1].casefold())
    if last is None or last.part_of_speech != "verb" or "tran" not in last.grammemes or (
            len(words) < 2):
        return None
    denied = words[-2].casefold() == "не"
    if not denied and not about:
        return None  # («Петя сидел и ел»)
    first = re.match(r"(.+?),?\s+(?:и|а потому|поэтому)\s+(?:ничего\s+|этого\s+)?не\s+\S+$",
                     clause.strip(" .!…"))
    names = tuple(filter(_one_of_people, words))
    return Line(_read(f"{first[1]}.") if first else (), names, _verbs(words), of_it=last.lemma,
                denied=denied, about=about) if names else None


def _one_of_people(word: str) -> bool:
    reads = DEFAULT_MORPHOLOGY.parse_word(word.casefold())
    return any(r.part_of_speech == "noun" and r.animacy == "animate" for r in reads) or (
        word[:1].isupper() and not any(r.is_known and r.part_of_speech != "noun" for r in reads))


def _told_to(clause: str) -> tuple[tuple[str, ...], bool]:
    """Who got to know by «Петя сказал Оле», «Оля узнала»: whoever is there but the one who told
    it, and with no other the one who did. And whether there is another."""
    people = [w for w in _WORD.findall(clause) if _one_of_people(w)]
    doers = [d.argument.head.surface for piece in re.split(r"\s+и\s+", clause)
             for t in _read(f"{piece[:1].upper()}{piece[1:]}.") for d in t.dependencies
             if d.role == "subject"]
    first = next((w for w in people if any(_same(w, d) for d in doers)), people[0]) if (
        people) else None
    others = tuple(w for w in people if not _same(w, first))
    return others or tuple(people), bool(others)


def story(texts: Iterable[str]) -> tuple[Line, ...]:
    from debilgi.language.unread_parts import sentences_of

    lines: list[Line] = []
    for one in (s for text in texts for s in sentences_of(text) if s and "?" not in s):
        line = _line(one)
        if line.about and (how := _SEEN_HOW.fullmatch(one)) and not any(
                line.about <= _lemmas(was.said) for was in lines):
            # («Маша видела, как Олег переложил кольцо в сумку»: told nowhere else, so told here)
            it = _line(f"{how[1][:1].upper()}{how[1][1:]}.")
            if it.thoughts:
                lines.append(it)
        lines.append(line)
    return tuple(lines)


_IN_TRUTH = re.compile(r"(?:а\s+)?где\s+(.+?)\s+на\s+самом\s+деле", re.IGNORECASE)
_WHERE_THINKS = re.compile(r"где\s+(.+?),\s+что\s+(.+)", re.IGNORECASE)
_BY_OPINION = re.compile(r"где,?\s+по\s+мнению\s+([\w-]+),?\s+(.+)", re.IGNORECASE)
_KNOWS_WHERE = re.compile(r"(.+?),\s+где\s+(.+)", re.IGNORECASE)
_SAW_HOW = re.compile(r"(.+?),\s+как\s+(.+)", re.IGNORECASE)
_KNOWS_THAT = re.compile(r"(.+?),\s+что\s+(.+)", re.IGNORECASE)


@lru_cache(maxsize=512)
def asked(question: str) -> Asked | None:
    """Whose mind a question may be about, and which thing in it."""
    line = question.strip()
    if not line.endswith("?"):
        return None
    line = line.rstrip("?! ")
    if (by := _IN_TRUTH.fullmatch(line)) and (thing := _thing_of(by[1])):
        return Asked("", thing, "", where=True, said=(thing, ""))
    if by := _BY_OPINION.fullmatch(line):
        thing = _thing_of(by[2])
        return None if thing is None else Asked(
            by[1], thing, "мнение", where=True, said=(f"По мнению {by[1]}, {thing}", ""))
    if (by := _WHERE_THINKS.fullmatch(line)) and (who := _who(by[1])) and (
            thing := _thing_of(by[2])):
        return Asked(who[0], thing, who[1], where=True, said=(f"{by[1]}, что {thing}", ""))
    if (by := _SAW_HOW.fullmatch(line)) and (who := _who(by[1])):
        return Asked(who[0], "", who[1], said=(who[2], f", как {by[2]}"), event=_lemmas(by[2]))
    if (by := _KNOWS_WHERE.fullmatch(line)) and (who := _who(by[1])) and (
            thing := _thing_of(by[2])):
        return Asked(who[0], thing, who[1], said=(who[2], f", где {by[2]}"))
    if (by := _KNOWS_THAT.fullmatch(line)) and (who := _who(by[1])):
        told = _read(f"{by[2][:1].upper()}{by[2][1:]}.")
        if len(told) == 1 and (thing := _stands(told[0])) is not None:
            return Asked(who[0], thing, who[1], told[0], said=(who[2], f", что {by[2]}"))
        return None
    for thought in _read(question):
        held = {d.role: d.argument for d in thought.dependencies}
        if thought.focus_role == "location" and {"subject", "direct_object"} <= set(held) and (
                held.get("location") and held["location"].head.lemma == "где"):
            verb = held["action_complement"].head.lemma if "action_complement" in held else (
                thought.predicate.lemma)
            words = _WORD.findall(line)[1:]
            return Asked(held["subject"].head.surface, held["direct_object"].head.surface, verb,
                         where=True, said=(" ".join(words), ""))
    return None


def _lemmas(text: str) -> frozenset[str]:
    return frozenset(r.lemma for w in _WORD.findall(text)
                     if (r := DEFAULT_MORPHOLOGY.best(w.casefold())) is not None)


def _who(clause: str) -> tuple[str, str, str] | None:
    """«знает ли Салли» → (Салли, знать, «Салли знает»)."""
    words = [w for w in _WORD.findall(clause) if w.casefold() != "ли"]
    verb = next((w for w in words if any(
        r.part_of_speech == "verb" for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold())[:1])), None)
    names = [w for w in words if w != verb and any(
        r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
        for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold()))]
    if verb is None or len(names) != 1 or len(words) != 2:
        return None
    lemma = DEFAULT_MORPHOLOGY.best(verb.casefold()).lemma
    return names[0], lemma, f"{names[0]} {verb.casefold()}"


def _thing_of(clause: str) -> str | None:
    """«лежит мяч», «мяч» → what is somewhere."""
    for word in _WORD.findall(clause):
        reads = DEFAULT_MORPHOLOGY.parse_word(word.casefold())
        if any(r.part_of_speech == "noun" and r.case == "nominative" for r in reads):
            return word
    return None


def _stands(thought: ClauseThought) -> str | None:
    """The thing a state tells the place of."""
    held = {d.role: d.argument for d in thought.dependencies}
    return held["subject"].head.surface if (
        thought.predicate.lemma == "быть" and not thought.negated
        and set(held) in ({"subject", "location"}, {"subject", "topic"})) else None


def _at(held: dict[str, ConceptArgument]) -> ConceptArgument | None:
    """«в саду», «у подъезда», «у Пети»."""
    return held.get("location") or (
        at if (at := held.get("topic")) is not None and at.preposition == "у" else None)


# --- living a story through --------------------------------------------------------------------


def _held(thought: ClauseThought) -> dict[str, ConceptArgument]:
    return {d.role: d.argument for d in thought.dependencies}


class _There:
    """Who is where the story goes on, and who is not."""

    def __init__(self, lesson: Lesson) -> None:
        self.lesson, self.known = lesson, aftermath.lesson()
        self.at: dict[str, str | None] = {}  # one → the place told of them
        self.away: set[str] = set()
        self.blind: set[str] = set()
        self.scene: set[str] = set()         # places where it goes on
        self.begun = False
        self.unsure: set[str] = set()        # did what nobody told the outcome of

    def key(self, name: str) -> str:
        return next((k for k in (*self.at, *self.away, *self.blind) if _same(k, name)),
                    name.casefold())

    def sees(self, who: str, thought: ClauseThought) -> bool:
        me = self.key(who)
        held = _held(thought)
        if any(role in _ACTS and _same(a.head.surface, who) for role, a in held.items()):
            return True
        if me in self.blind:
            return False
        doer = held.get("subject")
        if doer is None:
            return me not in self.away
        by = self.key(doer.head.surface)
        if self.at.get(me) and self.at.get(by):
            return self.at[me] == self.at[by]
        return me not in self.away

    def unsure_of(self, who: str, thought: ClauseThought) -> bool:
        return self.key(who) in self.unsure and not any(
            role in _ACTS and _same(a.head.surface, who) for role, a in _held(thought).items())

    def goes(self, thought: ClauseThought) -> None:
        """What a line changes in who is there."""
        held = _held(thought)
        doer = held.get("subject")
        if doer is None or not aftermath.asserted(thought):
            return
        me, verb = self.key(doer.head.surface), thought.predicate.lemma
        place = held["location"].head.lemma if "location" in held else None
        if thought.negated:
            if verb == "быть" and place and self.at.get(me) == place:
                self.at.pop(me)
            return
        if verb == "быть":
            if place:
                self.at[me] = place
            return
        if verb in self.lesson.on:
            self.blind.discard(me)
        if verb in self.lesson.off:
            self.blind.add(me)
        self.unsure.discard(me)
        found = self.known.after(thought) if self.known is not None else None
        after = found[0] if found else None
        moves = after is not None and "direct_object" not in held and "subject" in {
            p.of for p in after.places}
        near = moves and any(p.preposition == "у" for p in after.places) or (
            (to := held.get("topic")) is not None and to.preposition == "к")
        left = after is not None and (after.undoes == "subject" or moves and after.negated) or (
            purpose.FOR in held and place is None and purpose.goes(thought))  # («за хлебом»)
        moved = left or moves
        if not moved:
            if place:
                self.scene.add(place)
            if "direct_object" in held and me in self.away and not self.at.get(me):
                self.away.discard(me)  # (at work here again, though nobody told of coming back)
            self.begun = True
            if found is None and "direct_object" not in held and not (
                    self.lesson.off | self.lesson.on) & {verb}:
                self.unsure.add(me)  # («Петя отвернулся»: nobody told what comes of it)
            return
        if left:
            self.scene |= {p for p in (place, self.at.get(me)) if p}
            self.at[me] = None
            self.away.add(me)
            if near:
                self.unsure.add(me)
        elif place is not None and (place in self.scene or (
                not self.begun and not self.at.get(me))):
            self.scene.add(place)
            self.at[me] = None
            self.away.discard(me)
        else:
            if self.at.get(me):
                self.scene.add(self.at[me])
            if near:  # («отошла к окну», «пошла к врачу»: near by, or not)
                self.unsure.add(me)
            self.at[me] = place
            self.away.add(me)
        if verb in self.lesson.on and place is None:
            self.at[me] = None
            self.away.discard(me)
        self.begun = True


def seen_by(who: str, lines: Sequence[Line], lesson: Lesson, doubt: str = ""
            ) -> tuple[tuple[int, ClauseThought], ...]:
    """What of a story one has in mind, each with the line it is from: what they were there for,
    in the order of it, and what they were told. ``doubt``: a doing of theirs never met
    before says nothing here of whether they still see, so without what they may have ``missed``
    after it, or with what they may have ``found`` by it («подглядела»)."""
    there, mind, last = _There(lesson), [], ()
    for at, line in enumerate(lines):
        if line.of_it is not None and (line.of_it in lesson.sees or not line.thoughts):
            if line.of_it not in lesson.sees and doubt == "found" and any(
                    _same(n, who) for n in line.names):
                mind = [(i, t) for i in range(at) for t in lines[i].thoughts]
            if line.of_it in lesson.sees and any(_same(n, who) for n in line.names):
                # (of all that was told before, what is likest to what is said to be seen)
                like = [len(line.about & _lemmas(lines[i].said)) if lines[i].thoughts else 0
                        for i in range(at)]
                of = tuple((i, t) for i in range(at) for t in lines[i].thoughts if like[i] == max(
                    like) > 1) if line.about else last
                mind = [m for m in mind if m not in of] + ([] if line.denied else list(of))
            for thought in line.thoughts:  # («была в другой комнате …»)
                there.goes(thought)
            continue
        if line.content:
            if (lesson.told(line) or doubt == "found" and not line.denied) and any(
                    _same(n, who) for n in line.to):
                mind += [(at, t) for t in line.content]
            continue
        if line.thoughts:
            last = tuple((at, t) for t in line.thoughts)
        for thought in line.thoughts:
            unsure = there.unsure_of(who, thought)
            if unsure and doubt == "found" or there.sees(who, thought) and not (
                    unsure and doubt == "missed"):
                mind.append((at, thought))
            if (aftermath.asserted(thought) and not thought.negated
                    and thought.predicate.lemma in lesson.on and _held(thought).get("subject") and
                    "location" not in _held(thought)):
                there.away.discard(there.key(_held(thought)["subject"].head.surface))
            there.goes(thought)
            if doubt == "found" and there.key(who) in there.unsure and _same(
                    _held(thought)["subject"].head.surface, who):
                mind = [(i, t) for i in range(at + 1) for t in lines[i].thoughts]
            if thought.predicate.lemma in lesson.on and "location" not in _held(thought) and (
                    doer := _held(thought).get("subject")):
                there.away.discard(there.key(doer.head.surface))
    return tuple(mind)


def place_of(thing: str, facts: Sequence[ClauseThought]) -> ConceptArgument | None:
    """Where a thing is, by these facts and what followed of them; marked where what followed is
    only supposed."""
    return _placement(thing, facts)[0]


def _placement(thing, facts):
    stood, known, evidence = None, aftermath.lesson(), ()
    # Only observations enter here. The after-effects can still be tentative
    # and must retain their marker when phrased as a possibility.
    for t in aftermath.lived_through(tuple(t for t in facts if aftermath.asserted(t))):
        held = _held(t)
        if t.predicate.lemma != "быть" and "direct_object" in held and known is not None and (
                not t.negated and _same(held["direct_object"].head.surface, thing)
                and known.after(t) is None):
            stood = None  # («Вор вытащил билеты»: nobody told what comes of that)
        if t.predicate.lemma != "быть" or t.clause_kind != "statement" or (
                "subject" not in held or not _same(held["subject"].head.surface, thing)):
            continue
        where = _at(held)
        if t.negated:
            stood = None if where is None or stood is None or (
                (stood.preposition, stood.head.lemma) == (where.preposition, where.head.lemma)
            ) else stood
        elif where is not None and where.head.surface:
            evidence = t.evidence
            stood = where if "guess" not in t.evidence else replace(where, head=replace(
                where.head, features=(*where.head.features, _SUPPOSED)))
    return stood, evidence if stood else ()


# --- answering --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Known:
    """What one has in mind of a thing, beside how it is."""

    minds: ConceptArgument | None
    so: ConceptArgument | None
    witnessed: bool = False

    @property
    def right(self) -> bool:
        if self.minds is None or self.so is None or _place(self.minds) != _place(self.so):
            return False
        return self.witnessed or all(
            _SUPPOSED not in place.head.features for place in (self.minds, self.so))


def _place(argument: ConceptArgument | None) -> str | None:
    return None if argument is None else argument.head.lemma


def known_to(question: Asked, lines: Sequence[Line], lesson: Lesson, doubt: str = ""
             ) -> Known:
    from debilgi.language.semantic_graph import proposition_key

    seen = [t for _, t in seen_by(question.who, lines, lesson, doubt)]
    minds, heard = _placement(question.thing, seen)
    so, evidence = _placement(question.thing, [t for line in lines for t in line.thoughts])
    # A witness saw the destination of the very action both accounts rest on.
    # Matching two speculative destinations alone cannot establish knowledge.
    shared = set(heard).intersection(evidence)
    witnessed = so is not None and any(
        aftermath.asserted(t) and not t.negated and _place(_at(_held(t))) == _place(so)
        and f"answer_on:{proposition_key(t)!r}" in shared for t in seen)
    return Known(minds, so, witnessed)


def _verdict(question: Asked, known: Known, way: str):
    """The place asked for, or whether it is so; ``None``: nothing to go by."""
    if question.where:
        return _place(known.minds)
    if known.so is None and known.minds is None:
        return None
    if question.place is None:
        return known.right if way == "knowledge" else known.minds is not None
    told = _place(_at(_held(question.place)))
    in_mind = _place(known.minds) == told
    return in_mind and (way == "picture" or _place(known.so) == told)


def answer(question: str, texts: Iterable[str], lesson: Lesson | None = None,
           hedge: str = "наверное") -> str | None:
    """What to say to a question of what another one has in mind; ``hedge``: the word for what is
    only supposed."""
    if (about := asked(question)) is None or (lesson := lesson or learnt()) is None:
        return None
    if not about.who:  # («на самом деле»: beside what anyone thinks)
        so = place_of(about.thing, [t for line in story(texts) for t in line.thoughts])
        return None if so is None else _with_place(about.thing, so, hedge)
    if about.event:
        lines = story(texts)
        told = [i for i, line in enumerate(lines) if line.thoughts
                and about.event <= _lemmas(line.said)]
        if about.verb not in lesson.sees or not told:
            return None
        saw = told[-1] in {i for i, _ in seen_by(about.who, lines, lesson)}
        who, verb = about.said[0].split(" ", 1)
        return f"{who[:1].upper()}{who[1:]} {'' if saw else 'не '}{verb}{about.said[1]}."
    if (way := dict(lesson.minds).get(about.verb)) is None or _nouns(about.who) & {"я", "ты"}:
        return None
    lines = story(texts)
    if not any(_same(n, about.who) for line in lines for n in line.names):
        return None
    known = known_to(about, lines, lesson)
    found = _verdict(about, known, way)
    if found is None or any(_verdict(about, known_to(about, lines, lesson, doubt), way) != found
                            for doubt in ("missed", "found")):
        return None
    before, rest = about.said
    if about.where:
        return _with_place(before, known.minds, hedge)
    who, verb = before.split(" ", 1)
    return f"{who[:1].upper()}{who[1:]} {'' if found else 'не '}{verb}{rest}."


def _with_place(before: str, place: ConceptArgument, hedge: str) -> str | None:
    from debilgi.language.productive_nlg import realize_argument

    where = realize_argument(place, role="location")
    if not where:
        return None
    if _SUPPOSED in place.head.features:
        return f"{hedge.capitalize()}, {before} {where}."
    return f"{before[:1].upper()}{before[1:]} {where}."


def why(texts: Sequence[str], lesson: Lesson | None = None) -> str | None:
    """Why one has that in mind, after the last question of ``texts`` was answered: what they did
    not see, what they saw, or what they were told."""
    at = next((i for i in range(len(texts) - 1, -1, -1) if asked(texts[i]) is not None), None)
    if at is None or any(t.strip().endswith("?") for t in texts[at + 1:]) or (
            lesson := lesson or learnt()) is None or answer(texts[at], texts[:at], lesson) is None:
        return None
    about, lines = asked(texts[at]), story(texts[:at])
    mind = {i for i, t in seen_by(about.who, lines, lesson) if _is_of(t, about.thing)}
    all_of_it = [i for i, line in enumerate(lines) if any(
        _is_of(t, about.thing) for t in (*line.thoughts, *line.content))]
    missed = [i for i in all_of_it if i not in mind and lines[i].thoughts
              and i > max(mind, default=-1)]
    if missed:
        return _of_seeing(about.who, lines[missed[0]], lesson, denied=True)
    if not mind:
        return None
    line = lines[max(mind)]
    by_them = line.content or any(
        role in _ACTS and _same(a.head.surface, about.who)
        for t in line.thoughts for role, a in _held(t).items())
    return f"{line.said}." if by_them else _of_seeing(about.who, line, lesson)


def _is_of(thought: ClauseThought, thing: str) -> bool:
    return any(_same(a.head.surface, thing) for role, a in _held(thought).items()
               if role in {"subject", "direct_object"})


def _of_seeing(who: str, line: Line, lesson: Lesson, denied: bool = False) -> str | None:
    """«Салли не видела, как Энн переложила мяч в коробку.»"""
    from debilgi.language.heard_forms import heard

    book = heard()
    verb = max(sorted(lesson.sees - set(dict(lesson.minds))),
               key=lambda v: book.said.get(v, 0) if book else 0, default=None)
    read = next((r for r in DEFAULT_MORPHOLOGY.parse_word(who.casefold())
                 if r.part_of_speech == "noun" and r.case == "nominative"), None)
    if verb is None or read is None:
        return None
    many = read.number == "plural"
    form = DEFAULT_MORPHOLOGY.inflect(verb, tense="past", number="plural" if many else "singular",
                                      **({} if many else {"gender": read.gender or "masculine"}))
    first = line.said.split(" ", 1)[0]
    told = line.said if _one_of_people(first) and first[:1].isupper() and not any(
        r.is_known and not r.grammemes & {"Name", "Surn"}
        for r in DEFAULT_MORPHOLOGY.parse_word(first.casefold())[:1]) else (
            line.said[:1].lower() + line.said[1:])
    return f"{who[:1].upper()}{who[1:]} {'не ' if denied else ''}{form}, как {told}." if (
        form) else None


# --- the lesson -------------------------------------------------------------------------------


def learn(cases: Sequence[tuple[tuple[Line, ...], Asked, object]]) -> Lesson:
    """``cases``: (story, what was asked, the right answer: a place, or whether it is so). A word
    is taken to mean what makes a case come out right and spoils none that did."""
    lesson = Lesson()

    def right(with_: Lesson, case) -> bool:
        lines, question, so = case
        way = dict(with_.minds).get(question.verb)
        return way is not None and _verdict(question, known_to(question, lines, with_), way) == so

    for _ in range(3):  # (what one case leaves open another may settle)
        before = lesson
        for case in cases:
            if right(lesson, case):
                continue
            held = [c for c in cases if right(lesson, c)]
            fits = []
            for new in _may_mean(case, lesson):
                if not right(new, case):
                    continue
                broken = [c for c in held if not right(new, c)]
                if len(broken) == 1:  # («уснул» is right only with «проснулся» beside it)
                    new = next((more for more in _may_mean(broken[0], new)
                                if right(more, broken[0]) and right(more, case)), new)
                    broken = [c for c in held if not right(new, c)]
                if not broken:
                    fits.append(new)
            if fits:  # of those that do, the one that explains most
                lesson = max(fits, key=lambda new: sum(right(new, c) for c in cases))
        if lesson == before:
            break
    words = {v for lines, _, _ in cases for line in lines if line.another for v in line.verbs}
    return replace(lesson, telling=len(words) >= _ALL_WAYS and words <= lesson.tells)


def _may_mean(case, lesson: Lesson):
    """Each way one more word of a case may be taken."""
    lines, question, _ = case
    ways = [lesson] if question.verb in dict(lesson.minds) else [replace(lesson, minds=(
        *lesson.minds, (question.verb, way))) for way in ("picture", "knowledge")]
    for base in ways:
        yield base
        for line in lines:
            if line.of_it is not None and (line.of_it in lesson.sees or not line.thoughts):
                yield replace(base, sees=base.sees | {line.of_it})
            elif line.content:
                yield from (replace(base, tells=base.tells | {v}) for v in line.verbs)
            else:
                for t in line.thoughts:
                    doer = _held(t).get("subject")
                    if doer is not None and _same(doer.head.surface, question.who) and (
                            t.predicate.lemma != "быть"):
                        yield replace(base, off=base.off | {t.predicate.lemma})
                        yield replace(base, on=base.on | {t.predicate.lemma})


def learnt() -> Lesson | None:
    raw = os.environ.get(ENV_LESSON, "").strip()
    path = Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "who_saw.txt"
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    cases = []
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        told, question, so = (part.strip() for part in row.split("|"))
        if (about := asked(question)) is None:
            continue
        lines = story([told])
        cases.append((lines, about, {"да": True, "нет": False}.get(so.casefold(), so.casefold())))
    # This is one fixed shared developer lesson, not a cache of answers to
    # stories. Its unchanged search can reuse exact intermediate inflections.
    with aftermath._lesson_inflections():
        return learn(cases)
