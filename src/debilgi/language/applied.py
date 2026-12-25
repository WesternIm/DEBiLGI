"""What was told of a kind, or under a condition, taken to one case (``DEBILGI_THOUGHT_APPLY``).

«Рыбы дышат жабрами» and «Карп это рыба» give «Карп дышит жабрами»; «если сумма больше 1000
рублей, счёт подписывает директор» and «Сумма 5000 рублей» give «Счёт подписывает директор».

Of kinds: what was told of the one itself stands before what was told of its kind, and the nearer
kind before the farther one («Птицы летают», «Пингвины не летают»). A kind told of whole («все»,
«каждый») gives what is so; a kind only named («Собаки лают») has its exceptions, so it gives a
guess. What some of a kind did once («Собаки съели котлету») or do right now says nothing of the
kind.

Of conditions: what hangs on a condition holds when every part of the condition does, by what was
told or by what follows from it. A condition not met, or not known to be, gives nothing: it does
not say the thing is not so.
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language import thinking
from debilgi.language.own_talk import by_voice
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

APPLIED = "applied"
_EVERY = frozenset({"весь", "каждый", "любой", "всякий"})  # the words that name a kind whole
_NOW = frozenset({"сейчас", "теперь", "уже", "ещё", "пока", "сегодня", "опять", "снова"})


def _role(thought: ClauseThought, role: str) -> ConceptArgument | None:
    return next((d.argument for d in thought.dependencies if d.role == role), None)


def _present(thought: ClauseThought) -> bool:
    features = dict(thought.predicate.features)
    return features.get("tense", "present") == "present" and (
        features.get("aspect") != "perfective")


def _one(argument: ConceptArgument) -> tuple:
    """Which thing an argument names: the word, what it is like and whose it is."""
    return (argument.head.lemma, tuple(sorted(m.lemma for m in argument.modifiers)),
            tuple(m.lemma for m in argument.postmodifiers))


def every_such(text: str, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """«Все синие добрые», «Каждый богатый щедрый», «Все животные живые»: two words and nothing
    between, the first names a kind, by what they are or by what they are like, the second tells
    of all of it. With a mark between, the second may be what they are: «Все хвойные —
    деревья»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    said = re.fullmatch(r"\s*([^\W\d_]+)\s+([^\W\d_]+)(\s*[-—–]\s*(?:это\s+)?|\s+(?:это\s+)?)"
                        r"([^\W\d_]+)\s*([.!?]?)\s*", text)
    if said is None:
        return ()
    every, kind, told = said[1].casefold(), said[2], said[4]
    is_such = said[3].strip() and not any(
        r.part_of_speech == "noun" for r in DEFAULT_MORPHOLOGY.parse_word(kind.casefold()))

    def readings(word: str, *parts: str) -> list:
        return [r for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())
                if r.part_of_speech in parts and r.is_known and r.case == "nominative"
                and "ADJS" not in r.grammemes and "Apro" not in r.grammemes]

    def share(part: str) -> float:
        return sum(r.score for r in DEFAULT_MORPHOLOGY.parse_word(told.casefold())
                   if r.part_of_speech == part)

    of = "adjective"
    if is_such and share("noun") > share("adjective"):
        of = "noun"
    elif not readings(told, "adjective") or share("noun") > share("adjective"):
        return ()  # «все кошки — животные»: that is what they are
    alls = [r for r in DEFAULT_MORPHOLOGY.parse_word(every)
            if r.lemma in _EVERY and r.case == "nominative"]
    for whole in alls:
        # a thing where the word may be one («животные»), what it is like where it may not
        for is_ in (*readings(kind, "noun"), *readings(kind, "adjective")):
            for so in readings(told, of):
                if not is_.number == so.number == whole.number or is_.number == "singular" and (
                        of == "adjective" and so.gender != is_.gender
                        or whole.gender != is_.gender):
                    continue

                def word(reading, surface: str) -> ConceptLexeme:
                    return ConceptLexeme(reading.lemma, surface.casefold(), reading.part_of_speech,
                                         tuple(sorted(reading.features().items())))

                return (ClauseThought(
                    ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
                    (SemanticDependency("subject", ConceptArgument(
                        word(is_, kind), (word(whole, every),), grammatical_case="nominative")),
                     SemanticDependency("predicate_complement", ConceptArgument(
                         word(so, told), grammatical_case="nominative"))),
                    confidence=0.86, predicate_class="copular",
                    clause_kind="question" if said[5] == "?" else "statement"),)
    return ()


def is_a(fact: ClauseThought) -> tuple[ConceptArgument, str] | None:
    """(one, its kind) of «Карп это рыба», «Асель врач»; and of «Боб синий», what it is like."""
    one, kind = _role(fact, "subject"), _role(fact, "predicate_complement")
    if (one is None or kind is None or fact.clause_kind != "statement"
            or fact.predicate_class != "copular" or not _present(fact)
            or len(fact.dependencies) != 2 or kind.preposition or kind.postmodifiers
            or kind.head.part_of_speech not in {"noun", "adjective"}
            or one.head.part_of_speech != "noun" and not (
                one.head.part_of_speech == "adjective" and _of_all(one))
            or "indeclinable" in dict(kind.head.features)
            or any(m.part_of_speech == "number" or m.lemma in _EVERY and (a is kind or len(
                a.modifiers) > 1) for a in (one, kind) for m in a.modifiers)):
        return None
    return replace(one, modifiers=() if _of_all(one) else one.modifiers), kind.head.lemma


def _of_kinds_told(facts):
    """«Все вороны чёрные» may be of «ворона» and of «ворон»: where someone is told to be the one
    and no one the other, it is of that one."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    kinds = {link[1] for f in facts if not f.negated and (link := is_a(f)) is not None}

    def meant(fact: ClauseThought) -> ClauseThought:
        thing = _role(fact, "subject")
        if (thing is None or thing.head.part_of_speech != "noun" or thing.head.lemma in kinds
                or dict(thing.head.features).get("number") != "plural"):
            return fact
        may = {r.lemma: r for r in DEFAULT_MORPHOLOGY.parse_word(thing.head.surface.casefold())
               if r.part_of_speech == "noun" and r.lemma in kinds and r.number == "plural"}
        if len(may) != 1:
            return fact
        (lemma, read), = may.items()
        head = replace(thing.head, lemma=lemma, features=tuple(sorted({
            **dict(thing.head.features), "gender": read.gender}.items())))
        return replace(fact, dependencies=tuple(
            replace(d, argument=replace(thing, head=head)) if d.role == "subject" else d
            for d in fact.dependencies))

    return tuple(map(meant, facts)) if kinds else facts


def _none(word: ConceptLexeme) -> bool:
    return word.lemma == "никакой"


def _of_all(thing: ConceptArgument) -> bool:
    return len(thing.modifiers) == 1 and thing.modifiers[0].lemma in _EVERY


def _may_differ(link: ClauseThought) -> bool:
    """«Врачи умные» has its exceptions; «Все врачи умные» and «Кошки — млекопитающие» do not."""
    return not _of_all(_role(link, "subject")) and (
        _role(link, "predicate_complement").head.part_of_speech != "noun")


def _is_too(fact: ClauseThought, one: ConceptArgument) -> ClauseThought:
    """What is told of a kind by «be», of one of them: «Олег умный» of «Все врачи умные»."""
    from debilgi.language.semantic_graph import _agreeing_with

    return replace(fact, dependencies=tuple(replace(d, argument=one if d.role == "subject" else (
        replace(d.argument, head=_agreeing_with(d.argument.head, one.head))))
        for d in fact.dependencies))


def _of_kind(fact: ClauseThought, conditional: bool = False) -> tuple[str, bool] | None:
    """(the kind, told of all of it) of «Рыбы дышат жабрами», «Каждый студент сдаёт экзамен»."""
    kind = _role(fact, "subject")
    if (kind is None or kind.preposition or kind.postmodifiers
            or kind.head.part_of_speech not in {"noun", "adjective"}
            or kind.head.entity_kind == "name"
            or any(d.role in {"time", "unread"} for d in fact.dependencies)
            or any(w.lemma in _NOW for d in fact.dependencies
                   for w in (d.argument.head, *d.argument.modifiers))):
        return None
    every = len(kind.modifiers) == 1 and (  # («ни один кот не …» is told of all of them)
        kind.modifiers[0].lemma in _EVERY or fact.negated and _none(kind.modifiers[0]))
    if not _present(fact) and not every:
        return None  # («студенты сдали экзамен»: some did; «каждый студент сдал» is all)
    if kind.modifiers and not every:
        return None  # «эти собаки», «наши кошки»: some of them
    many = dict(kind.head.features).get("number") == "plural"
    return (kind.head.lemma, every) if every or many or conditional else None


def _instead(argument: ConceptArgument, kind: str, one: ConceptArgument) -> ConceptArgument:
    """``one`` where the kind stood: as the thing itself or as whose it is («плотность тела»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def named(word: ConceptLexeme) -> ConceptLexeme:
        case = dict(word.features).get("case") or argument.grammatical_case
        features = {**dict(one.head.features), **({"case": case} if case else {})}
        said = one.head.surface if case in {None, "nominative"} else DEFAULT_MORPHOLOGY.inflect(
            one.head.lemma, case=case, number=features.get("number"))
        return replace(one.head, surface=said or one.head.surface,
                       features=tuple(features.items()))

    if argument.head.lemma == kind and all(
            m.lemma in _EVERY or _none(m) for m in argument.modifiers):
        return replace(argument, head=named(argument.head), modifiers=one.modifiers,
                       postmodifiers=one.postmodifiers)
    return replace(argument, postmodifiers=tuple(
        named(m) if m.lemma == kind else m for m in argument.postmodifiers))


def _said_of(fact: ClauseThought, kind: str, one: ConceptArgument) -> ClauseThought:
    """What was told of the kind, said of the one; the doing agrees with it anew."""
    features = tuple((k, one_of) for k, one_of in fact.predicate.features
                     if k not in {"number", "gender"})
    predicate = fact.predicate if fact.predicate_class == "copular" else replace(
        fact.predicate, features=features, surface=fact.predicate.lemma)
    return replace(fact, predicate=predicate, dependencies=tuple(
        replace(d, argument=_instead(d.argument, kind, one)) for d in fact.dependencies))


@by_voice(2048)
def _parts_of(condition: str) -> tuple[ClauseThought, ...]:
    """What a condition says, part by part, or ``()`` when any of it is not understood."""
    from debilgi.language.semantic_graph import read_thoughts

    _, _, said = condition.partition(" ")  # the word that opens it («если», «когда»)
    words = said.casefold().split()
    if not said or "или" in words or "бы" in words:
        return ()
    parts = tuple(t for t in read_thoughts(said[:1].upper() + said[1:] + ".",
                                           perspective="other") if t.clause_kind == "statement")
    if any(d.role in {"unread", "condition"} for t in parts for d in t.dependencies) or (
            len(parts) <= words.count("и")) or "guess" in {e for t in parts for e in t.evidence}:
        return ()
    return parts


def as_condition(text: str) -> str:
    """«Вода кипит при температуре выше 100 градусов»: what a doing goes on at, with how much of
    it, is a condition, and is said as one («…, если температура выше 100 градусов»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = re.search(r"(?i)(?<!\w)при ([а-яё]+)((?: [а-яё]+)*?) ([а-яё]+ее|[а-яё]+ше|ниже)"
                      r"((?: \d+(?:[.,]\d+)?)? [а-яё]+)(?!\w)", text)
    if found is None or re.search(r"(?i)(?<!\w)(?:если|когда)(?!\w)", text):
        return text
    thing, whose, how, than = found.groups()

    def is_a(word: str, case: str) -> bool:
        return any(r.part_of_speech == "noun" and r.case == case
                   for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold()))

    if not (is_a(thing, "prepositional") and all(is_a(w, "genitive") for w in whose.split())
            and is_a(than.split()[-1], "genitive") and any(
                "COMP" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(how.casefold()))):
        return text
    of = next(r for r in DEFAULT_MORPHOLOGY.parse_word(thing.casefold())
              if r.part_of_speech == "noun" and r.case == "prepositional")
    itself = DEFAULT_MORPHOLOGY.inflect(of.lemma, case="nominative", number=of.number)
    before, after = text[:found.start()].rstrip(), text[found.end():]
    said = f"если {itself or of.lemma}{whose} {how}{than}"
    if not before:
        said, rest = said[:1].upper() + said[1:], after.lstrip(" ,")
        return f"{said}, {rest}" if re.search(r"\w", rest) else text
    if re.search(r"\w", after):
        return text
    return f"{before.rstrip(',')}, {said}{after}"


def _whose(part: ClauseThought, one: ConceptArgument) -> ClauseThought | None:
    """«Вода кипит, если температура выше …»: with no one named, it is the water's own."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    thing = _role(part, "subject")
    if (thing is None or part.predicate_class != "copular" or thing.postmodifiers
            or thing.modifiers or thing.head.part_of_speech != "noun"
            or one.head.part_of_speech != "noun" or one.modifiers
            or thing.head.lemma == one.head.lemma):
        return None
    features = dict(one.head.features)
    said = DEFAULT_MORPHOLOGY.inflect(one.head.lemma, case="genitive",
                                      number=features.get("number", "singular"))
    owner = replace(one.head, surface=said or one.head.surface, features=tuple(sorted(
        {**features, "case": "genitive"}.items())))
    return replace(part, dependencies=tuple(
        replace(d, argument=replace(d.argument, postmodifiers=(owner,)))
        if d.role == "subject" else d for d in part.dependencies))


def supposing(question: ClauseThought, facts):
    """«Вода кипит при 120 градусах?»: (the question itself, the records with what it supposes,
    what was said of it), or ``None``. What is so much is what the told condition measures."""
    at = next((d for d in question.dependencies if d.role == "topic" and (
        d.argument.preposition == "при") and d.argument.modifiers and all(
            m.part_of_speech == "number" for m in d.argument.modifiers)), None)
    if at is None:
        return None
    from debilgi.language.semantic_graph import conditional

    unit = at.argument.head.lemma
    for fact in facts:
        if not conditional(fact) or fact.predicate.lemma != question.predicate.lemma:
            continue
        for part in _parts_of(_role(fact, "condition").head.surface):
            than = _role(part, "comparison") or _role(part, "predicate_complement")
            if than is None or than.head.lemma != unit or not than.modifiers:
                continue
            thing = _role(part, "subject")
            many = replace(than, modifiers=at.argument.modifiers, grammatical_case="nominative")
            supposed = replace(
                part, evidence=(), negated=False, dependencies=tuple(
                    d for d in part.dependencies if d.role == "subject") + (
                        SemanticDependency("predicate_complement", many),))
            others = tuple(f for f in facts if not (
                (one := _role(f, "subject")) is not None and one.head.lemma == thing.head.lemma
                and (so := _role(f, "predicate_complement")) is not None
                and so.head.lemma == unit))
            return replace(question, dependencies=tuple(
                d for d in question.dependencies if d is not at)), (*others, supposed), at
    return None


def _based_on(facts, *marks: str) -> tuple[str, ...]:
    from debilgi.language.semantic_graph import proposition_key

    return tuple(dict.fromkeys((f"rule:{APPLIED}", *marks, *(
        e for f in facts for e in (
            [e for e in f.evidence if e.startswith("answer_on:")]
            if any(m.startswith("rule:") for m in f.evidence)
            else [f"answer_on:{proposition_key(f)!r}"])))))


def _holds(part: ClauseThought, facts):
    """(the records it rests on, whether that is a guess) when a part of a condition is so."""
    from debilgi.language.semantic_graph import _moves_on_records, proposition_key

    asked = replace(part, clause_kind="question", focus_role=None, negated=False, evidence=())
    for kind, thought in _moves_on_records(asked, facts, single=frozenset(), applying=True):
        if kind in {"answer", "guess"}:
            if thought.negated != part.negated or "correction" in thought.evidence or (
                    _role(thought, "condition") is not None):
                return None
            keys = {e for e in thought.evidence if e.startswith("answer_on:")}
            used = tuple(f for f in facts if f"answer_on:{proposition_key(f)!r}" in keys)
            return (used, kind == "guess") if used else None
    return None


def applied(question: ClauseThought, told: tuple[ClauseThought, ...]) -> tuple:
    """What follows of single things from what was told of kinds and under conditions, as far as
    it may bear on ``question``; ``told`` holds the facts and what was said only under a
    condition, in the order they were told."""
    from debilgi.language.held_thoughts import asserted
    from debilgi.language.semantic_graph import conditional, proposition_key

    facts = _of_kinds_told(asserted(told))
    under, doings = [], {question.predicate.lemma}
    rest = [(t, _parts_of(_role(t, "condition").head.surface)) for t in told
            if conditional(t) and t.clause_kind == "content"]
    while near := [(t, parts) for t, parts in rest if parts and t.predicate.lemma in doings]:
        under += near  # what is asked, and what that hangs on in its turn
        rest = [item for item in rest if item not in near]
        doings |= {p.predicate.lemma for _, parts in near for p in parts}
    known = {proposition_key(f, signed=False) for f in facts}
    made: list[ClauseThought] = []

    def add(thought: ClauseThought) -> bool:
        key = proposition_key(thought, signed=False)
        if key in known:
            return False  # told of it itself, or given by a nearer kind
        known.add(key)
        made.append(thought)
        return True

    links: dict = {}  # which one → (itself, [(kind, the record)])
    for fact in facts:
        if fact.negated:
            continue
        link = is_a(fact)
        if link is not None and link[0].head.lemma != link[1]:
            links.setdefault(_one(link[0]), (link[0], []))[1].append((link[1], fact))
    from debilgi.config import own_word_enabled

    unsettled: list = []  # (the record that it is of a kind, which has another sense too)
    if own_word_enabled():
        from debilgi.language.nuances import SECOND, UNSURE, sense_of

        for key, (one, kinds) in list(links.items()):
            # («Дима человек. Дима волк», where a group goes by «волки»: no beast)
            senses = [sense_of(one, kind, [k for k, _ in kinds], told) for kind, _ in kinds]
            links[key] = one, [k for k, (sense, _) in zip(kinds, senses, strict=True)
                               if sense != SECOND]
            unsettled += [(fact, "guess" if sense else f"{UNSURE}{kind}")
                          for (kind, fact), (sense, told_so) in zip(kinds, senses, strict=True)
                          if sense != SECOND and not told_so]
    lines = []  # (one, kind, the records that say so), nearer kinds first
    for one, kinds in links.values():
        seen, frontier = {one.head.lemma}, [(k, (f,)) for k, f in kinds]
        while frontier:
            following = []
            for kind, why in frontier:
                if kind in seen:
                    continue
                seen.add(kind)
                lines.append((one, kind, why))
                following += [(k, (*why, f)) for k, f in links.get((kind, (), ()), (None, ()))[1]]
            frontier = following
    general: dict = {}  # kind → what was told of it, the later word first
    for fact in reversed(facts) if lines else ():
        if fact.clause_kind == "statement" and fact.predicate.lemma in doings and (
                of := _of_kind(fact)) is not None and (fact.negated or is_a(fact) is None):
            general.setdefault(of[0], []).append((fact, of[1]))
    found = []  # (from how many records it follows, what follows)
    for one, _kind, why in lines if "быть" in doings else ():
        if len(why) > 1:  # «Барсик — кошка», «Кошки — животные»: so is he
            open_ = [mark for f, mark in unsettled if any(f is w for w in why)]
            guess = open_ or any(map(_may_differ, why[1:])) or any(
                "guess" in f.evidence for f in why)
            found.append((len(why), replace(_is_too(why[-1], one), evidence=_based_on(
                why, *(("guess", *open_) if guess else ())), confidence=round(
                    min(f.confidence for f in why) * (0.5 if guess else 0.8), 3))))
    for one, kind, why in lines:
        for fact, every in general.get(kind, ()):
            used = (*why, fact)
            open_ = [mark for f, mark in unsettled if any(f is w for w in why)]
            guess = open_ or not every or any("guess" in f.evidence for f in used) or any(
                map(_may_differ, why[1:]))
            found.append((len(used), replace(_said_of(fact, kind, one), evidence=_based_on(
                used, *(("guess", *open_) if guess else ())), confidence=round(
                    min(f.confidence for f in used) * (0.5 if guess else 0.8), 3))))
    if own_word_enabled():
        # «Люди не звери», «Волки звери», and Дима was told to be both: one of the two was said
        # in some other sense of the word, and which one is not known
        nearest: dict = {}  # what → from how many records, and both ways or one
        for far, thought in found:
            key = proposition_key(thought, signed=False)
            if key not in nearest or far < nearest[key][0]:
                nearest[key] = far, {thought.negated}
            elif far == nearest[key][0]:
                nearest[key][1].add(thought.negated)
        known |= {key for key, (_, ways) in nearest.items() if len(ways) > 1}
    for _, thought in found:
        add(thought)

    cases = []  # (what holds under it, the condition's parts, the records behind, a guess)
    for thought, parts in under:
        bare = replace(thought, clause_kind="statement", dependencies=tuple(
            d for d in thought.dependencies if d.role != "condition"))
        cases.append((bare, parts, (thought,), "guess" in thought.evidence))
        of = _of_kind(bare, conditional=True)
        for one, kind, why in lines if of else ():
            if kind == of[0]:
                cases.append((_said_of(bare, kind, one), tuple(
                    _said_of(p, kind, one) for p in parts), (*why, thought), True))
    waiting = cases  # those that what was found last may bear on; at first, all of them
    while waiting and thinking.goes_on():
        came = set()
        for bare, parts, why, guess in waiting:
            if proposition_key(bare, signed=False) in known or not thinking.goes_on():
                continue
            one = _role(bare, "subject")
            held = [_holds(p, (*facts, *made)) or (
                (own := one and _whose(p, one)) and _holds(own, (*facts, *made)))
                or None for p in parts]
            if any(h is None for h in held):
                continue
            used = tuple(dict.fromkeys((*why, *(f for records, _ in held for f in records))))
            guess = guess or any(g for _, g in held) or any("guess" in f.evidence for f in used)
            if add(replace(bare, evidence=_based_on(
                    used, *(("guess",) if guess else ())), confidence=round(
                        min(f.confidence for f in used) * (0.5 if guess else 0.8), 3))):
                came.add(bare.predicate.lemma)
        waiting = [case for case in cases if any(p.predicate.lemma in came for p in case[1])]
    return tuple(made)
