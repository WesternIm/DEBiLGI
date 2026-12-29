"""«Сколько яблок осталось у Пети?» answered from what was told, by heaps
(``DEBILGI_THOUGHT_NUMBERS``).

What words do to a heap is learnt from a lesson of small told cases (``DEBILGI_RECKONING_LESSON``)
and from the talk itself: a story whose end was told as well is one more case. With no lesson
nothing is reckoned.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.own_talk import by_the_book, by_voice
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.reckoning.hearing import (
    _ASKED,
    _INSTEAD,
    _many,
    heard,
    left_open,
    number_words,
    tells,
    told_of,
    went_past,
)
from debilgi.reckoning.stories import CannotBe, NotTold, Stories, Told

ENV_LESSON = "DEBILGI_RECKONING_LESSON"
RECKONED = "reckoned"
_POINTS_BACK = frozenset({"он", "она", "оно", "они"})
_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Lesson:
    numbers: dict[str, int]
    stories: Stories


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "reckoning.txt"


def lesson() -> Lesson | None:
    path = lesson_path()
    try:
        with by_the_book():
            return _learnt(path, path.stat().st_mtime_ns, _ears())
    except OSError:
        return None


def _ears() -> tuple[tuple[str, str], ...]:
    """What the lesson is heard with: heard by other ears, it is learnt anew."""
    # Keep the identical prefix and sorted key; unrelated environment values
    # need not be decoded for every counted word in shares.tokens().
    return tuple(sorted((key, os.environ[key]) for key in os.environ
                        if key.startswith("DEBILGI_THOUGHT")))


@by_voice(2)
@thinking.aside
def _learnt(path: Path, _changed: int, _heard_with) -> Lesson:
    numbers: dict[str, int] = {}
    stories, cases = Stories(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@"):  # the rhyme one counts by; «@ 100 сто»: what a number is called
            first, *words = line[1:].split()
            if first.isdigit():
                numbers |= dict.fromkeys(words, int(first))
            else:
                numbers = number_words([first, *words])
        elif line.startswith("#"):  # each part of the lesson stands on the ones before it
            stories.add(cases)
            cases = []
        elif line.strip():
            story, question, answer = line.split("|")
            if (case := told_in(story, question, numbers)) is not None:
                cases.append((*case, int(answer)))
    stories.add(cases)
    return Lesson(numbers, stories)


def told_in(story: str, question: str, numbers) -> tuple[list[Told], Told] | None:
    """A told story and what is asked of it. ``None``: some of it was not heard."""
    from debilgi.language.semantic_graph import read_thoughts

    thoughts = []
    for sentence in re.split(r"(?<=[.!?])\s+", f"{story.strip()} {question.strip()}"):
        found = read_thoughts(sentence, perspective="other")
        if not found or went_past(sentence, found, numbers):
            return None
        thoughts += found
    told = heard(thoughts, numbers)
    if not told or not told[-1].asks or any(t.asks for t in told[:-1]) or (
            left_open(thoughts, told, numbers)):
        return None
    return told[:-1], told[-1]


def asks_how_many(question: ClauseThought) -> bool:
    return _bare_amount(question) or question.focus_role is not None and any(
        d.role == question.focus_role and any(m.lemma == "сколько" for m in d.argument.modifiers)
        for d in question.dependencies)


def _bare_amount(question: ClauseThought) -> bool:
    """«Сколько стоят 3 билета?», «сколько стоит один билет?»: so much of a thing not named, and
    how many of another it is asked of."""
    if question.clause_kind != "question" or (known := lesson()) is None:
        return False
    told = tells(question, known.numbers)
    return bool(told) and told[-1].many == _ASKED and told[-1].thing is None and (
        len(told) > 1 or told[-1].each is not None)


def as_how_many(question: ClauseThought, facts) -> ClauseThought:
    """``_bare_amount`` with the thing named that such a doing was told in: «сколько рублей»."""
    if not _bare_amount(question):
        return question
    named = next((d.argument for f in reversed(facts) if f.predicate.lemma == (
        question.predicate.lemma) and f.clause_kind == "statement" for d in f.dependencies
        if d.role == "direct_object" and any(
            m.part_of_speech == "number" or m.surface.isdigit() for m in d.argument.modifiers)),
        None)
    if named is None:
        return question
    of = tuple(f for f in named.head.features if f[0] != "count")
    amount = replace(named, head=replace(named.head, features=of), modifiers=(
        ConceptLexeme("сколько", "сколько", "number"),), grammatical_case="accusative")
    left = tuple(replace(d, argument=replace(d.argument, modifiers=tuple(
        m for m in d.argument.modifiers if m.lemma != "сколько")))
        for d in question.dependencies if d.argument.head.lemma != "сколько")
    return replace(question, focus_role="direct_object", dependencies=(
        *left, SemanticDependency("direct_object", amount)))


def reckoned(question: ClauseThought, facts) -> ClauseThought | None:
    """The question with the number found, or ``None`` where the story does not give it."""
    if not asks_how_many(question) or (known := lesson()) is None:
        return None
    facts = _parts_told([f for f in facts if f.clause_kind == "statement" and not f.negated],
                        question, known)
    told = heard((*facts, question), known.numbers)
    if not told or not told[-1].asks or any(t.asks for t in told[:-1]) or left_open(
            [*facts, question], told, known.numbers):
        return None
    known.stories.supposed = None
    try:
        number = known.stories.answer(told[:-1], told[-1])
    except NotTold:
        return None
    except CannotBe as why:
        return _could_not(why.told, facts, known.numbers)
    return replace(
        question, focus_role=None, clause_kind="statement",
        evidence=(*question.evidence, *_rests_on(question, facts, known.numbers), RECKONED,
                  *(("guess",) if known.stories.supposed else ())),
        dependencies=tuple(replace(d, argument=_so_many(d.argument, number, (
            "accusative" if d.role == "direct_object" else "nominative")))
                           if d.role == question.focus_role else d for d in question.dependencies))


def _parts_told(facts: list[ClauseThought], question: ClauseThought, known: Lesson
                ) -> list[ClauseThought]:
    """«У Пети было 120 рублей. Петя потратил четверть.»: a part of what there was by then, so
    he spent 30. Told of a part of something else, or not a whole number of them, it is left."""
    made: list[ClauseThought] = []
    for fact in facts:
        part = next(((d, share) for d in fact.dependencies if d.role in {
            "direct_object", "subject", "unread"} and (share := _share(d.argument)) is not None),
            None)
        whole = None if part is None else _there_was(made, question, known)
        if whole is None or any(
                w.lemma != whole[0].head.lemma for w in part[0].argument.postmodifiers) or (
                whole[1] * part[1]).denominator != 1:
            made.append(fact)
            continue
        dep, share = part
        role = "direct_object" if dep.role == "unread" else dep.role
        thing = replace(whole[0], modifiers=tuple(
            m for m in whole[0].modifiers if m.part_of_speech != "number") + (
            ConceptLexeme("сколько", "сколько", "number"),), postmodifiers=())
        so_many = _so_many(thing, int(whole[1] * share), (
            "accusative" if role == "direct_object" else "nominative"))
        made.append(replace(fact, dependencies=tuple(
            replace(d, role=role, argument=so_many) if d is dep else d
            for d in fact.dependencies)))
    return made


def _share(argument: ConceptArgument):
    """«четверть», «25%»: what part it is, where it is one."""
    from debilgi.config import thought_shares_enabled
    from debilgi.reckoning import shares

    if not thought_shares_enabled() or argument.preposition or (
            signs := shares.lesson()) is None:
        return None
    said = " ".join((*(m.surface for m in argument.modifiers), argument.head.surface))
    values = shares._values(shares.tokens(said), said, signs.signs)
    return values[0].worth if len(values) == 1 and values[0].name == "%" and (
        values[0].end == len(shares.tokens(said))) else None


def _there_was(before: list[ClauseThought], question: ClauseThought, known: Lesson):
    """(the thing, how many) of the heap told of last, as it was by then."""
    counted = [(f, d.argument) for f in before for d in f.dependencies
               if d.role in {"subject", "direct_object"}
               and _many(d.argument, known.numbers)[0] not in {None, _ASKED}]
    if not counted:
        return None
    _, thing = counted[0]
    if len(counted) == 1:
        return thing, Fraction(_many(thing, known.numbers)[0])
    told = heard((*before, question), known.numbers)
    if not told or not told[-1].asks or any(t.asks for t in told[:-1]):
        return None
    try:
        return thing, Fraction(known.stories.answer(told[:-1], told[-1]))
    except (NotTold, CannotBe):
        return None


def _could_not(told: Told | None, facts, numbers) -> ClauseThought | None:
    """«Петя не мог отдать 9 яблок»: the doing the story stumbles on, said not to have been able
    to be."""
    from debilgi.language.semantic_graph import proposition_key

    fact = next((f for f in facts if told and (t := told_of(f, numbers)) is not None and (
        t.verb, t.many, t.holders) == (told.verb, told.many, told.holders)), None)
    if fact is None and told and 0 <= told.doing < len(facts):
        fact = facts[told.doing]  # («не могла купить 3 булки по 60»: what is paid follows of it)
    if fact is None or fact.predicate.lemma == "быть" or not any(
            d.role == "subject" for d in fact.dependencies):
        return None
    of = dict(fact.predicate.features)
    could = DEFAULT_MORPHOLOGY.inflect("мочь", tense="past", number=of.get("number", "singular"),
                                       **({"gender": of["gender"]} if "gender" in of else {}))
    if of.get("tense") != "past" or could is None:
        return None
    doing = ConceptArgument(ConceptLexeme(fact.predicate.lemma, fact.predicate.lemma, "verb", (
        ("aspect", of.get("aspect", "")), ("transitivity", of.get("transitivity", "")))))
    return replace(
        fact, negated=True, evidence=(f"answer_on:{proposition_key(fact)!r}", RECKONED),
        predicate=ConceptLexeme("мочь", could, "verb", tuple(sorted({
            **of, "aspect": "imperfective", "transitivity": "intransitive"}.items()))),
        dependencies=(*(d for d in fact.dependencies if d.role == "subject"),
                      SemanticDependency("action_complement", doing),
                      *(replace(d, head="action_complement") for d in fact.dependencies
                        if d.role != "subject")))


def _rests_on(question: ClauseThought, facts, numbers) -> tuple[str, ...]:
    """The records that tell an amount of what is asked about, or of what those tell of."""
    from debilgi.language.semantic_graph import proposition_key

    def names(thought) -> set[str]:
        return {d.argument.head.lemma for d in thought.dependencies}

    telling = [f for f in facts if told_of(f, numbers) is not None]
    about = names(question)
    about |= set().union(*(names(f) for f in telling if names(f) & about))
    return tuple(f"answer_on:{proposition_key(f)!r}" for f in telling if names(f) & about)


def unheard(question: ClauseThought, lines, held) -> bool:
    """An amount the person told in one of their ``lines`` (id, text) is in no record of it, and
    it may be of what is asked: what is reckoned without it would be wrong. ``held``: (id, thought)
    of the records."""
    from debilgi.language.by_places import told_whole
    from debilgi.language.semantic_graph import proposition_key, read_thoughts

    if (known := lesson()) is None:
        return True

    def may_be(word: str) -> set[str]:
        return {r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)}

    # (not «я» and «ты»: every line of a person's own names them)
    asked = set().union(*(may_be(d.argument.head.surface.casefold())
                          for d in question.dependencies
                          if d.argument.head.part_of_speech != "pronoun"))
    kept: dict[str, list[ClauseThought]] = {}
    for source, thought in held:
        kept.setdefault(source, []).append(thought)
    keys = {proposition_key(t) for _, t in held}
    about = False  # the line before told of what is asked
    for source, text in lines:
        words = {w for said in re.findall(r"[^\W\d_]+", text.casefold()) for w in may_be(said)}
        named = bool(words & asked)
        does = any(r.part_of_speech == "verb" for w in re.findall(r"[^\W\d_]+", text.casefold())
                   for r in DEFAULT_MORPHOLOGY.parse_word(w)[:1])
        # (a line said after that, by itself, goes on about it where it does what amounts change
        # by, or points back: «Съел почти все», «Они сгнили»; «Спать хочу» does neither)
        goes_on = about and bool(words & (known.stories.effects.keys() | _POINTS_BACK))
        if "?" not in text and does and (named or goes_on) and source not in kept and any(
                not told_whole(read_thoughts(s, perspective="user")) for s in re.split(
                    r"(?<=[.!?])\s+", text) if re.search(r"\w", s)):
            return True  # («Он съел почти все груши», and no word of it was understood)
        about = named and source in kept
        if "?" in text or not went_past(text, kept.get(source, ()), known.numbers):
            continue
        # (what was told before in the same words is kept once, by the line that told it first)
        again = [t for s in re.split(r"(?<=[.!?])\s+", text)
                 for t in read_thoughts(s, perspective="user") if proposition_key(t) in keys]
        if not went_past(text, (*kept.get(source, ()), *again), known.numbers):
            continue
        if words & asked or words & set(_INSTEAD):
            return True
    return False


def changed_since(question: ClauseThought, told: list[ClauseThought]) -> bool:
    """After the last amount told of what is asked («У Пети 10 груш.»), something was done with it
    with no number to it («Груши сгнили.», «Петя съел почти все.»): how many there are now is not
    told. ``told``: in the order it was told."""
    if (known := lesson()) is None:
        return False
    named = {d.argument.head.lemma for d in question.dependencies}
    things = {d.argument.head.lemma for d in question.dependencies
              if any(m.lemma == "сколько" for m in d.argument.modifiers)}

    def heads(thought):
        return {d.argument.head.lemma for d in thought.dependencies}

    def counted(thought):
        return any(dict(d.argument.head.features).get("count") or any(
            m.part_of_speech == "number" or m.lemma in known.numbers
            for m in d.argument.modifiers) or _share(d.argument) is not None
            for d in thought.dependencies)

    since = max((i for i, t in enumerate(told) if t.predicate.lemma == "быть" and counted(t)
                 and things & heads(t)), default=None)
    if since is None:
        return False
    return any(
        t.clause_kind == "statement" and not t.negated and not counted(t)
        and dict(t.predicate.features).get("tense") == "past" and any(
            r.aspect == "perfective" for r in DEFAULT_MORPHOLOGY.parse_word(t.predicate.surface)
            if r.lemma == t.predicate.lemma)
        and (things & heads(t) or t.predicate.lemma in known.stories.effects and named & heads(t))
        for t in told[since + 1:])


def _so_many(thing: ConceptArgument, number: int, place: str) -> ConceptArgument:
    """The thing asked of with its number, in the form the number asks for («3 яблока»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.scales import _counted_as

    keeps = not any(r.case == "genitive" for r in DEFAULT_MORPHOLOGY.parse_word(
        thing.head.surface.casefold()) if r.part_of_speech == "noun")
    said, forms = thing.head.surface, sorted(_counted_as(str(number)), reverse=True)
    if not keeps and forms != [("genitive", "plural")]:
        # (the question has the form that goes with many: «сколько лет» — «25 лет»)
        made = [DEFAULT_MORPHOLOGY.inflect(thing.head.lemma, case=case, number=many)
                for case, many in forms if case == "genitive" or many == "singular"]
        said = next(filter(None, made), said)
    count = ConceptLexeme(str(number), str(number), "number")
    return replace(thing, grammatical_case=place, modifiers=tuple(
        count if m.lemma == "сколько" else m for m in thing.modifiers), head=replace(
            thing.head, surface=said, features=tuple(sorted({
                **dict(thing.head.features), "case": place, "count": str(number)}.items()))))


def same_number(one: ClauseThought, other: ClauseThought, role: str) -> bool:
    numbers = lesson().numbers
    return len({_many(d.argument, numbers)[0] for t in (one, other) for d in t.dependencies
                if d.role == role}) == 1


def asked_of_both(asked) -> ClauseThought | None:
    """«Сколько книг у Алии и Дамира?», read as asked of each, as the one question it is."""
    from debilgi.language.joined import together

    if len(asked) < 2 or not all(map(asks_how_many, asked)):
        return None
    return next((one for role in ("topic", "subject", "indirect_object")
                 if (one := together(asked, role)) is not None), None)
