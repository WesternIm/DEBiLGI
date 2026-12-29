"""Lines that name no doing: where a thing is, who has it, how it is somewhere
(``DEBILGI_THOUGHT_BEING``).

«Ключи на полке», «У Сони есть собака», «В субботу концерт», «Глебу скучно», «На улице холодно»:
the doing is «be», said or not. What such a line can hold is the same whatever it speaks of: a
thing, or a state no one does («холодно»); where, when, at whom or to whom; and «не», «нет». The
pieces come in any order, each is known by its form, and all of the line has to be made of them,
or it is left to the other readers. A line that lacks what it is about, or what it tells of it
(«Скоро на сцену», «Книгу на стол»), says no such thing.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace

from debilgi.language.function_words import SAYS_WHERE
from debilgi.language.joined import TOLD_AS, TOLD_TOGETHER
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.scales import _AS_HEARD, _Line, _parts, _written_large
from debilgi.language.time_spans import _UNITS

_WHERE = SAYS_WHERE
# what a thing is of or for, and whom it came from («Фильм о войне», «Письмо от Ани»)
_TIES = {"о": "prepositional", "про": "accusative", "от": "genitive", "из": "genitive",
         "для": "genitive", "без": "genitive"}
_BESIDE = {"с": "instrumental", "от": "genitive"}  # «рядом с домом», «далеко от дома»
_SPELLED = {"об": "о", "обо": "о", "ото": "от", "изо": "из",
            "во": "в", "со": "с", "подо": "под", "надо": "над", "передо": "перед"}
_HERE = frozenset({"здесь", "тут", "там"})
_ORDER = frozenset({"теперь", "тогда", "сначала", "сперва", "потом"})
_DAY = frozenset({"сейчас", "сегодня", "вчера", "завтра", "позавчера", "послезавтра"})
_AHEAD = frozenset({"завтра", "послезавтра"})
_STATE = "predicate_complement"
_NOTHING = frozenset({"что", "это", "то", "всё", "все"})  # «в этом смысл»: no thing and no place
_MOSTLY = 5  # a form this much oftener another case is that case
_WHICH = frozenset({"какой", "каков", "чей", "который"})


class _Clause(_Line):
    """A clause whose things may be read with whose they are («на столе Оли») or without («на
    столе ваза», «Оля дома»)."""

    whose = True

    def thing_at(self, i: int, case: str):
        def fits(r) -> bool:
            return r.features().get("case") == case

        if self.reading(i, lambda r: r.part_of_speech in {"adjective", "participle"} and fits(
                r)) is not None and self.reading(i + 1, lambda r: r.part_of_speech == "noun"
                                                 and r.is_known and fits(r)) is not None:
            return None  # «на чёрном море»: the first word says what the second is like
        return super().thing_at(i, case)

    def thing(self, i: int, case: str):
        from debilgi.language.whole_line import place_in

        found = super().thing(i, case)
        if found is not None and not _together(found[0], self.readings[i:]):
            return None
        if found is not None and (owners := found[0].postmodifiers) and (
                len(owners) > 1 or dict(found[0].head.features).get("animacy") == "animate") and (
                place_in(self.readings[found[1] - 1])):
            # («Сын Саши дома»: where he is, no house of anyone's)
            found = replace(found[0], postmodifiers=owners[:-1]), found[1] - 1
        if found is None or self.whose or not found[0].postmodifiers:
            return found
        return replace(found[0], postmodifiers=()), found[1] - len(found[0].postmodifiers)


def _together(thing: ConceptArgument, readings) -> bool:
    """The qualities stand in the form of their thing («какой породы» do not), and a form that
    is first of all another case is that case («Удачи на экзамене!»)."""
    of = dict(thing.head.features)
    for n, _ in enumerate(thing.modifiers):
        if not any(r.case == thing.grammatical_case and r.number == of.get("number") and (
                r.number == "plural" or not r.gender or r.gender == of.get("gender"))
                for r in readings[n] if r.part_of_speech in {"adjective", "participle"}):
            return False
    if (thing.grammatical_case != "nominative" or thing.modifiers
            or thing.head.part_of_speech == "pronoun"):
        return True
    own = [r for r in readings[0] if r.lemma == thing.head.lemma]
    likely = {c: sum(r.score for r in own if r.case == c) for c in ("nominative", "genitive")}
    return likely["genitive"] < _MOSTLY * likely["nominative"]


@dataclass
class _Told:
    """What was found of a clause so far."""

    thing: ConceptArgument | None = None
    state: ConceptArgument | None = None
    where: ConceptArgument | None = None
    when: ConceptArgument | None = None
    at: ConceptArgument | None = None
    whom: ConceptArgument | None = None
    tie: ConceptArgument | None = None
    each: ConceptArgument | None = None  # «по 4 конфеты»
    be: ConceptLexeme | None = None
    none: bool = False  # «нет», «не было»: the thing stands in the form that says it is not
    negated: bool = False
    focus: str | None = None
    order: list = field(default_factory=list)

    def put(self, place: str, value) -> bool:
        if getattr(self, place):
            return False
        setattr(self, place, value)
        self.order.append(place)
        return True


def _word(lemma: str, part: str = "adverb") -> ConceptArgument:
    return ConceptArgument(ConceptLexeme(lemma, lemma, part))


# (how many, with no number: «В лесу много грибов»)
_MANY = frozenset({"много", "мало", "немного", "немало", "несколько"})


def _how_many(line: _Line, i: int, asks: bool):
    """«три кота», «5 окон», asked «сколько … котов» → (thing with its number, next)."""
    from debilgi.config import thought_loose_enabled
    from debilgi.language.whole_line import place_in

    word = line.word(i)
    if not asks and not word.isdigit() and not (word in _MANY and thought_loose_enabled()) and (
            line.reading(i, lambda r: "NUMR" in r.grammemes and r.case == "nominative") is None):
        return None
    at, qualities = i if asks else i + 1, []
    while len(qualities) < 2 and (quality := line.reading(
            at, lambda r: r.part_of_speech in {"adjective", "participle"} and r.is_known and (
                r.number == "plural" and r.case in {"genitive", "nominative"}))) is not None and (
                    quality is line.readings[at][0] or quality.score >= line.readings[at][0].score):
        qualities.append(ConceptLexeme(quality.lemma, line.word(at), "adjective", quality.grammemes
                                       and tuple(sorted(quality.features().items()))))
        at += 1  # («3 красных яблока»)
    counted = line.reading(at, lambda r: r.part_of_speech == "noun" and r.is_known and (
        r.case == "genitive" or word.isdigit() and r.case == "nominative"))
    if counted is None and (asks or word.isdigit()) and at < len(line.readings) and (
            line.readings[at]) and all(
            r.part_of_speech == "noun" and not r.is_known for r in line.readings[at]):
        # («Сколько тенге было …»: a word no dictionary holds is counted in the form it has)
        many = "сколько" if asks else word
        return ConceptArgument(ConceptLexeme(line.word(at), line.word(at), "noun", (
            *_AS_HEARD, *(() if asks else (("count", word),)))), (
                ConceptLexeme(many, many, "number"),), grammatical_case="nominative"), at + 1
    if counted is None or line.readings[at][0].part_of_speech != "noun" and (
            counted.score < line.readings[at][0].score):  # («20 пирожков»: as much a thing)
        return None
    of = line.reading(at + 1, lambda r: r.part_of_speech == "noun" and r.is_known and (
        r.case == "genitive"))  # («80 литров воды»)
    if of is not None and (line.readings[at + 1][0].part_of_speech != "noun"
                           or line.word(at + 1) in _HERE or place_in(line.readings[at + 1])):
        of = None  # («2 кота дома»)
    return ConceptArgument(
        ConceptLexeme(counted.lemma, line.word(at), "noun", (
            *_AS_HEARD, *(() if asks else (("count", word),)))),
        (ConceptLexeme("сколько" if asks else word, "сколько" if asks else word, "number"),
         *qualities),
        postmodifiers=() if of is None else (ConceptLexeme(
            of.lemma, line.word(at + 1), "noun", tuple(sorted(of.features().items()))),),
        grammatical_case="nominative"), at + 1 + (of is not None)


def _so_many_in(line: _Line, i: int, case: str):
    """«в 4 коробках», «на двух полках»: a thing with its number, where something is."""
    from debilgi.config import thought_numbers_enabled

    word = line.word(i)
    if not thought_numbers_enabled() or not word.isdigit() and line.reading(
            i, lambda r: "NUMR" in r.grammemes and r.case == case) is None or (
            found := line.thing(i + 1, case)) is None or dict(
                found[0].head.features).get("number") != "plural":
        return None
    said = line.reading(i, lambda r: "NUMR" in r.grammemes and r.case == case)
    count = ConceptLexeme(said.lemma if said else word, word, "number")
    return replace(found[0], modifiers=(count, *found[0].modifiers)), found[1]


def _place(line: _Line, i: int):
    """A piece that says where → (argument, next)."""
    from debilgi.language.time_spans import _CALENDAR
    from debilgi.language.whole_line import place_in

    word = line.word(i)
    if word in _HERE or place_in(line.readings[i]):
        return _word(word), i + 1
    prep = _SPELLED.get(word, word)
    if prep in _WHERE:
        found = _so_many_in(line, i + 1, _WHERE[prep]) or line.thing(i + 1, _WHERE[prep])
        if found and found[0].head.lemma not in _CALENDAR | _NOTHING:
            return replace(found[0], preposition=prep), found[1]
        return None
    near = _SPELLED.get(line.word(i + 1), line.word(i + 1))
    if near in _BESIDE and line.reading(i, lambda r: r.part_of_speech == "adverb") is not None:
        found = line.thing(i + 2, _BESIDE[near])
        if found:
            return replace(found[0], preposition=f"{word} {near}"), found[1]
    if word == "рядом":
        return _word(word), i + 1
    if all(line.reading(i, lambda r, part=part: r.part_of_speech == part) is not None
           for part in ("adverb", "preposition")) and line.compared(i) is None and (
               found := line.thing(i + 1, "genitive")):
        return replace(found[0], preposition=word), found[1]  # «позади дивана»
    return None


def _tied(line: _Line, i: int):
    """«о войне», «для мамы», «из чего» → (argument, next)."""
    prep = _SPELLED.get(line.word(i), line.word(i))
    asked = line.reading(i + 1, lambda r: r.lemma in {"кто", "что"} and r.case == _TIES[prep])
    found = (ConceptArgument(ConceptLexeme(
        asked.lemma, line.word(i + 1), "pronoun", (("case", _TIES[prep]),)),
        grammatical_case=_TIES[prep]), i + 2) if asked is not None and line.asked else (
            line.thing(i + 1, _TIES[prep]))
    return None if found is None or found[0].head.lemma in _NOTHING and not line.asked else (
        replace(found[0], preposition=prep), found[1])


def _being(line: _Clause) -> ClauseThought | None:
    if (thought := _pieces(line)) is None:
        line.whose = False
        thought = _pieces(line)
    return thought or _to_whom(line)


def _to_whom(line: _Clause) -> ClauseThought | None:
    """«Мне нужна помощь», «Маме понятен вопрос», «Кому нужны очки?», «Что тебе нужно?»: what a
    thing is to someone, in the short form that agrees with the thing."""
    from debilgi.config import own_word_enabled

    if not own_word_enabled():
        return None
    line.whose = False
    whom = trait = thing = be = None
    negated, i, size = False, 0, len(line.tokens)
    while i < size:
        word, found = line.word(i), None
        if word == "не" and not negated and trait is None:
            negated, i = True, i + 1
            continue
        if (said := line.reading(i, lambda r: r.lemma == "быть" and "VERB" in r.grammemes)) and (
                be is None):
            be, i = line.lexeme(i, said), i + 1
            continue
        if (short := line.reading(i, lambda r: "ADJS" in r.grammemes)) and trait is None and (
                line.readings[i][0].part_of_speech != "noun"):
            trait, i = (short, i), i + 1
            continue
        if line.asked and word in {"кому", "что", "кто"} and i == 0:
            case = "dative" if word == "кому" else "nominative"
            found = ConceptArgument(ConceptLexeme(
                "кто" if word == "кому" else word, word, "pronoun", (("case", case),)),
                grammatical_case=case), 1
            whom, thing = (found[0], thing) if case == "dative" else (whom, found[0])
        elif whom is None and (found := line.thing(i, "dative")) is not None:
            whom = found[0]
        elif thing is None and (found := _how_many(line, i, False) or line.thing(
                i, "nominative")) is not None:
            thing = found[0]
        if found is None:
            return None
        i = found[1]
    if None in (whom, trait, thing) or thing.head.lemma in _NOTHING - {"что"}:
        return None
    short, at = trait
    is_, of = short.features(), dict(thing.head.features)
    if numbered(thing) or thing.head.lemma == "что":
        agrees = is_.get("gender") == "neuter" or numbered(thing) and is_.get("number") == "plural"
    elif of.get("number") == "plural" or is_.get("number") == "plural":
        agrees = of.get("number") == is_.get("number")
    else:
        agrees = not of.get("gender") or of["gender"] == is_.get("gender")
    if not agrees:
        return None
    quality = ConceptArgument(ConceptLexeme(short.lemma, line.word(at), "adjective", tuple(
        (k, is_[k]) for k in ("gender", "number") if is_.get(k))), grammatical_case="nominative")
    return line.told(be or ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)), [
        SemanticDependency("subject", thing), SemanticDependency(_STATE, quality),
        SemanticDependency("indirect_object", whom)], negated)


def _pieces(line: _Clause) -> ClauseThought | None:
    from debilgi.config import own_word_enabled
    from debilgi.language.time_spans import _PARTS_OF_DAY, _SEASONS

    told, i, size = _Told(), 0, len(line.tokens)
    words = [line.word(k) for k in range(size)]
    # («Дождя не было», «машины у Оли нет»: the thing can stand before what says it is not)
    absent = "нет" in words or any(a == "не" and line.reading(
        k + 1, lambda r: r.lemma == "быть" and "VERB" in r.grammemes) is not None
        for k, a in enumerate(words[:-1]))
    focus = {"где": ("where", "location"), "когда": ("when", "manner"),
             "кому": ("whom", "indirect_object")}
    while i < size:
        word = line.word(i)
        if (short := line.reading(i, lambda r: r.lemma in _DAY)) is not None:
            word = short.lemma  # («щас», «седня»)
        if word == "не" and not told.negated:
            told.negated, i = True, i + 1
            continue
        if word == "нет" and told.be is None and i + (told.thing is None) <= size:
            told.none = told.negated = True
            told.be, i = ConceptLexeme("быть", "нет", "verb", (("tense", "present"),)), i + 1
            continue
        if told.be is None and own_word_enabled() and (came := line.reading(
                i, lambda r: r.lemma == "стать" and "VERB" in r.grammemes and (
                    r.features().get("gender") == "neuter"
                    or r.features().get("person") == "third"))) is not None:
            told.be, i = line.lexeme(i, came), i + 1  # («Собаке стало плохо»)
            continue
        if (be := line.reading(i, lambda r: r.lemma == "быть" and "VERB" in r.grammemes
                               and "impr" not in r.grammemes)) is not None:
            if told.be is not None:
                return None
            told.be, i = line.lexeme(i, be), i + 1
            continue
        if line.asked and word in focus and i == 0:
            place, told.focus = focus[word]
            told.put(place, _word(word) if word != "кому" else ConceptArgument(ConceptLexeme(
                "кто", "кому", "pronoun", (("case", "dative"),)), grammatical_case="dative"))
            i += 1
            continue
        if word in _DAY or word in _ORDER and size > 2 or line.reading(
                i, lambda r: r.case == "instrumental" and (
                    r.lemma in _PARTS_OF_DAY | _SEASONS | {"день", "лето"})) is not None:
            if not told.put("when", _word(word)):
                return None
            i += 1
            continue
        if (state := line.reading(i, lambda r: "Prdx" in r.grammemes)) is not None and (
                word not in _MANY | {"рядом"} and line.word(i + 1) not in _BESIDE):
            if not told.put("state", _word(state.lemma)):
                return None
            i += 1
            continue
        if told.where is not None and told.thing is None and i == size - 1 and own_word_enabled(
                ) and line.reading(i, lambda r: "ADVB" in r.grammemes) is not None and (
                    line.reading(i, lambda r: "ADJS" in r.grammemes and "neut" in r.grammemes)
                ) is not None:
            # («В доме тихо»: how it is there, though no one calls «тихо» a state)
            if not told.put("state", _word(word)):
                return None
            i += 1
            continue
        if word == "у":
            found = line.thing(i + 1, "genitive")
            if found is None or not told.put("at", replace(found[0], preposition="у")):
                return None
            if line.asked and found[0].head.lemma == "кто":
                told.focus = "topic"
            i = found[1]
            continue
        if _SPELLED.get(word, word) in _TIES and own_word_enabled() and (
                found := _tied(line, i)) is not None and (told.thing is not None or (
                    line.asked and i == 0 and found[0].head.lemma in {"кто", "что"})):
            if not told.put("tie", found[0]):
                return None
            told.focus = "topic" if i == 0 else told.focus
            i = found[1]
            continue
        if word == "по" and told.thing is not None and numbered(told.thing) and (
                found := _how_many(line, i + 1, False)) is not None:
            told.put("each", replace(found[0], preposition="по"))
            i = found[1]
            continue
        if (found := _place(line, i)) is not None:
            if not told.put("where", found[0]):
                return None
            if told.order[-2:] == ["thing", "where"] and found[0].head.part_of_speech == (
                    "adverb") and line.word(i) not in _HERE and line.reading(
                    i, lambda r: r.case == "genitive") and dict(
                    told.thing.head.features).get("animacy") == "inanimate":
                return None  # «крыша дома» names the roof
            i = found[1]
            continue
        if line.asked and i == 0 and word == "сколько":
            told.focus, i = "subject", 1  # («Сколько у меня сестёр?»)
            continue
        many = told.focus == "subject" and line.word(0) == "сколько"
        if many and told.thing is not None and all(
                r.part_of_speech == "adverb" for r in line.readings[i]):
            if not told.put("when", _word(word)):  # («Сколько у них яблок вместе?»)
                return None
            i += 1
            continue
        found, place = _how_many(line, i, many), "thing"
        if found is not None:
            if absent and not many:
                return None  # «Нет у меня два кота»: the «нет» is of something before
        elif line.asked and i == 0 and word in {"кто", "что"}:
            found = ConceptArgument(ConceptLexeme(word, word, "pronoun", (
                ("case", "nominative"),)), grammatical_case="nominative"), 1
            told.focus = "subject"
        elif absent:
            found = line.thing(i, "genitive")
        if found is None and (found := line.thing(i, "nominative")) is None:
            found, place = line.thing(i, "dative"), "whom"
        if found is None or not told.put(place, found[0]):
            return None
        i = found[1]
    return _whole(line, told)


def _whole(line: _Line, told: _Told) -> ClauseThought | None:
    """The clause as a thought, when it tells something of something."""
    thing, state, now = told.thing, told.state, False
    if (thing is None) == (state is None) or thing is not None and told.whom is not None and (
            not numbered(thing)):
        return None
    if thing is not None and numbered(thing) and (thing.head.lemma in _UNITS) != (
            told.whom is not None):
        return None  # («у него 5 лет»: a time, no thing of his; «Оле 5 лет» is her age)
    if told.tie is not None and (told.at or told.where or told.whom or state or told.negated or (
            thing.head.part_of_speech != "noun"
            or dict(thing.head.features).get("animacy") == "animate")):
        return None  # (a thing alone is told of so, and by nothing else)
    about = [a for a in (told.where, told.when, told.at, told.whom, told.tie) if a is not None]
    bare = not about and thing is not None and told.focus is None and (
        told.be is not None and thing.head.part_of_speech == "noun"
        and dict(thing.head.features).get("animacy") == "inanimate"
        and dict(thing.head.features).get("case") == (  # «Дождя не было», «Был дождь?»
            "genitive" if told.negated else "nominative"))
    if not about and not bare and not (state is not None and told.be is not None):
        return None
    if thing is not None:
        head = thing.head
        if head.lemma in _NOTHING - {"что"} or any(m.lemma in _WHICH for m in thing.modifiers):
            return None
        living = head.part_of_speech == "pronoun" or dict(head.features).get(
            "animacy") == "animate"
        if told.when is not None and len(about) == 1 and living and told.be is None and (
                told.focus is None):
            return None  # «Я сейчас», «Оля завтра»: something is left unsaid
        if told.negated and told.at is not None and not told.none and told.be is None:
            return None  # «У Оли не машина»: another thing is meant
        if told.none and head.part_of_speech == "noun":
            from debilgi.language.morphology import DEFAULT_MORPHOLOGY

            head = replace(head, surface=DEFAULT_MORPHOLOGY.inflect(
                head.lemma, case="nominative",
                number=dict(head.features).get("number") or "singular")
                or head.surface)
        thing = replace(thing, grammatical_case="nominative", head=replace(
            head, features=tuple(("case", "nominative") if k == "case" else (k, v)
                                 for k, v in head.features)))
    elif told.at is not None:
        return None
    if told.when is not None and told.when.head.lemma in {"сейчас", "теперь"} and len(about) > 1:
        told.when, now = None, True  # «Я сейчас на работе»: what is, is now
    be = told.be or ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    if be.lemma == "стать" and (state is None or thing is not None):
        return None  # («стало сил», «Оля стала тише»: another thing is told)
    if be.surface in {"есть", "нет"}:
        be = replace(be, features=(("tense", "present"),))
    pieces = [("subject", thing), ("indirect_object", told.whom), (_STATE, state),
              ("topic", told.at), ("location", told.where), ("manner", told.when),
              ("topic", told.each), ("topic", told.tie)]
    thought = line.told(be, [SemanticDependency(role, a) for role, a in pieces if a is not None],
                        told.negated)
    if told.when is not None and told.when.head.lemma in _AHEAD and told.be is None:
        # «Завтра экзамен»: it is not there yet
        thought = replace(thought, semantic_time=replace(thought.semantic_time, tense="future"))
    if now:
        thought = replace(thought, semantic_time=replace(
            thought.semantic_time, deictic=None, anchor=None, start=None, end=None))
    return replace(thought, focus_role=told.focus)


def read_being(line, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """The clauses of a line (its words, or as the parser read it) when each of them only says
    what is, or ``()``."""
    from debilgi.language.line_core import things_not_names
    from debilgi.language.time_spans import with_time, without_time

    text = line if isinstance(line, str) else line.text
    if len(text) > 160:
        return ()
    if why := re.fullmatch(r"(?i)\s*почему\s+([^?.!]+\?)\s*", text):
        asked = read_being(why[1], perspective)  # «Почему мне холодно?»: the cause of what is
        cause = SemanticDependency("cause", _word("почему"))
        return tuple(replace(t, focus_role="cause", dependencies=(*t.dependencies, cause))
                     for t in asked) if len(asked) == 1 and asked[0].focus_role is None else ()
    found = _read(text, line, perspective, _being)
    apart = None if found else without_time(text)
    if apart is not None and apart[0]:
        rest, when = apart
        found = tuple(with_time(t, when) for t in _read(
            rest, rest, perspective, lambda clause: _being(clause) or _only(clause), single=True))
    return tuple(things_not_names(t, text) for t in found)  # («нет света»: no one called so)


def _read(text: str, line, perspective: str, read, single: bool = False) -> tuple:
    from debilgi.language.soundness import tells_of_a_doing
    from debilgi.language.structured_utterance import analyze_structured_utterance

    structure = analyze_structured_utterance(text) if isinstance(line, str) else line
    large = _written_large(structure)
    clauses = _parts(structure.tokens)
    if single and len(clauses) != 1:
        return ()
    found = []
    for tokens, asked in clauses:
        def clause(words, asked=asked):
            return _Clause(words, perspective, asked, structure, large)

        each = _each(clause(tokens))
        thoughts = [read(clause(words)) for words in each]
        if None in thoughts or any(d.role == "predicate_complement" and tells_of_a_doing(
                d.argument.head) for t in thoughts for d in t.dependencies):
            return ()  # («Рому заскамил Вася»: something was done, and nobody is a «заскамил»)
        if len(each) > 1:
            mark = TOLD_TOGETHER + hashlib.sha1(text.casefold().encode()).hexdigest()[:10]
            thoughts = [replace(t, evidence=(*t.evidence, mark, f"{TOLD_AS}{i}"))
                        for i, t in enumerate(thoughts)]
        # («Утром было холодно, а днём тепло»: the second says «было» no more, and means it)
        was = found[-1].predicate if found else None
        past = was is not None and dict(was.features).get("tense") == "past"
        found.extend(replace(t, predicate=replace(
            t.predicate, features=was.features, surface=was.surface)) if (
                past and t.semantic_time.tense == "past" and t.predicate.surface == "быть"
                and t.predicate.features == (("tense", "present"),)) else t for t in thoughts)
    return tuple(found)


def _each(line: _Clause) -> list:
    """«Мама и папа дома»: the clause of each of the things joined in it."""
    words = [line.word(i) for i in range(len(line.tokens))]
    if words.count("и") != 1 or line.asked:
        return [line.tokens]
    at = words.index("и")

    def one(i: int, case: str = "nominative"):  # («8 шаров и 3 кубика»: each with its number)
        return case == "nominative" and _how_many(line, i, False) or line.thing(i, case)

    their = words[at + 1:at + 2] == ["у"]  # («у Дениса и у Макса»)
    if one(at + 1) is None and "у" not in words[:at] and line.whose:
        return [line.tokens]
    line.whose = False
    for start in range(at):
        of_whom = start > 0 and words[start - 1] == "у"
        if their and not of_whom or start and not of_whom and line.reading(
                start - 1, lambda r: r.part_of_speech == "preposition"):
            continue
        case, after = "genitive" if of_whom else "nominative", at + 1 + their
        first, second = one(start, case), one(after, case)
        if first and second and first[1] == at:
            return [[*line.tokens[:at], *line.tokens[second[1]:]],
                    [*line.tokens[:start], *line.tokens[after:]]]
    return [line.tokens]


def _only(line: _Line) -> ClauseThought | None:
    """«Собрание» of «Собрание в четверг»: a thing, or a state, that the time is told of."""
    line.whose = True  # («Мой день рождения в мае»: whose it is belongs to the thing)
    i = 1 if line.word(0) == "не" else 0
    state = len(line.tokens) == i + 1 and line.reading(i, lambda r: "Prdx" in r.grammemes)
    found = None if state else line.thing(i, "nominative")
    be = ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    if state:
        return line.told(be, [SemanticDependency(_STATE, _word(state.lemma))], bool(i))
    if found is None or found[1] != len(line.tokens) or line.asked or (
            found[0].head.part_of_speech != "noun"
            or dict(found[0].head.features).get("animacy") == "animate"):
        return None
    return line.told(be, [SemanticDependency("subject", found[0])], bool(i))


def told_what(text: str, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """«Стены белые», «Клара ворона»: two words that may each stand in another form too («у
    стены», «крыло ворона»), and together only tell what the first is or is like."""
    from debilgi.language.soundness import sound

    if len(text) > 60 or not 2 <= len(re.findall(r"[\w-]+", text)) <= 3:
        return ()
    return sound(_read(text, text, perspective, _two_words, single=True), text)


_WHAT_IS = re.compile(r"\s*(что\s+такое|кто\s+так(?:ой|ая|ое|ие))\s+(.{3,80}?)\s*(\?+)\s*", re.I)


def asked_what(text: str, read) -> tuple[ClauseThought, ...]:
    """«Что такое виртуальное адресное пространство?»: what is asked about is read as it is told
    of anywhere else, however many words name it, and then asked about."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if (asked := _WHAT_IS.fullmatch(text)) is None:
        return ()
    what, thing, mark = asked.groups()
    for ending in ("ет", "ют"):
        told = read(f"{thing[:1].upper()}{thing[1:]} существу{ending}.")
        places = {d.role: d.argument for d in told[0].dependencies} if len(told) == 1 else {}
        if set(places) != {"subject"} or told[0].predicate.lemma != "существовать":
            continue
        named = places["subject"]
        held = [w for x in (named.head, *named.modifiers, *named.postmodifiers)
                for w in re.findall(r"[\w-]+", x.surface)]
        if len(held) != len(re.findall(r"[\w-]+", thing)) or not any(
                r.part_of_speech == "noun"
                for r in DEFAULT_MORPHOLOGY.parse_word(named.head.surface)):
            return ()
        short = read(f"{what} {named.head.surface}{mark}")
        if len(short) == 1 and short[0].focus_role == "predicate_complement":
            return (replace(short[0], dependencies=tuple(
                replace(d, argument=named) if d.role == "subject" else d
                for d in short[0].dependencies)),)
    return ()


def _two_words(line: _Line) -> ClauseThought | None:
    negated = len(line.tokens) == 3 and line.word(1) == "не"
    if len(line.tokens) != 2 + negated:
        return None
    words = line.readings[0], line.readings[1 + negated]
    pairs = [(one, other) for one in words[0] for other in words[1]
             if one.case == other.case == "nominative" and one.number == other.number
             and one.is_known and other.is_known and one.part_of_speech == "noun" and (
                 other.part_of_speech == "adjective" and (
                     one.number == "plural" or not one.gender or one.gender == other.gender)
                 or other.part_of_speech == "noun" and one.grammemes & {"Name", "Surn"}
                 # («Петра брат»: first of all whose brother it is)
                 and one.case == words[0][0].case and "anim" in other.grammemes)]
    if not pairs or not any(  # what is no riddle was read, or doubted, with the rest
            r.case not in {None, "nominative"} or r.part_of_speech == "verb"
            for reads in words for r in reads):
        return None
    one, other = max(pairs, key=lambda p: p[0].score * p[1].score)

    def argument(read, i: int) -> ConceptArgument:
        surface = line.tokens[i].surface
        name = bool(read.grammemes & {"Name", "Surn"})
        return ConceptArgument(ConceptLexeme(
            read.lemma, surface if name else surface.casefold(), read.part_of_speech,
            tuple(sorted(read.features().items()))), grammatical_case="nominative")

    return line.told(ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)), [
        SemanticDependency("subject", argument(one, 0)),
        SemanticDependency(_STATE, argument(other, 1 + negated))], negated)


# --- what stands -----------------------------------------------------------------------------

def _role(thought: ClauseThought, role: str) -> ConceptArgument | None:
    return next((d.argument for d in thought.dependencies if d.role == role), None)


def says_it(thought: ClauseThought, text: str) -> bool:
    """The words read back are the very thought («Глебу скучно.»)."""
    from debilgi.config import thought_being_enabled
    from debilgi.language.semantic_graph import proposition_key

    if not thought_being_enabled() or not (of_being(thought) or to_whom(thought)):
        return False
    heard = read_being(text.split(", ", 1)[1] if "guess" in thought.evidence and ", " in text
                       else text, "self")
    return len(heard) == 1 and heard[0].clause_kind == thought.clause_kind and (
        proposition_key(heard[0]) == proposition_key(thought))


def of_being(thought: ClauseThought) -> bool:
    """The thought tells what is (where, when, at whom, how), and no doing."""
    roles = {d.role for d in thought.dependencies}
    if thought.predicate.lemma == "стать":
        return "subject" not in roles and _STATE in roles
    return thought.predicate.lemma == "быть" and bool(roles & {"location", "topic", "manner"} or (
        "subject" not in roles and _STATE in roles) or "indirect_object" in roles and any(
            d.role == "subject" and numbered(d.argument) for d in thought.dependencies))


def no_ones(thought: ClauseThought) -> bool:
    """A state that is somewhere or with someone, and that no one does («холодно»)."""
    from debilgi.config import thought_being_enabled
    from debilgi.language.no_doer import nobodys

    return nobodys(thought) or thought_being_enabled() and of_being(thought) and all(
        d.role != "subject" for d in thought.dependencies)


def numbered(thing: ConceptArgument) -> bool:
    """Whether a thing is told or asked of with its number («три кота», «сколько котов»)."""
    return any(m.part_of_speech == "number" for m in thing.modifiers)


def standing_places(facts) -> tuple:
    """Without where a thing was told to be before it was told to be elsewhere."""
    last: dict = {}
    for i, fact in enumerate(facts):
        if (key := _placed(fact)) is not None:
            last[key] = i
    return tuple(f for i, f in enumerate(facts) if (key := _placed(f)) is None or last[key] == i)


def _placed(fact: ClauseThought) -> tuple | None:
    thing = _role(fact, "subject")
    if (thing is None or fact.negated or fact.clause_kind != "statement"
            or fact.predicate.lemma != "быть" or len(fact.dependencies) != 2):
        return None
    if numbered(thing) and (whose := _role(fact, "topic") or _role(fact, "location")):
        # how many of them there are is what was told last
        return (thing.head.lemma, whose.preposition, whose.head.lemma, tuple(
            m.lemma for m in (*whose.modifiers, *whose.postmodifiers)),
            dict(fact.predicate.features).get("tense", "present"))
    if _role(fact, "location") is None:
        return None
    return (thing.head.lemma, tuple(m.lemma for m in (*thing.modifiers, *thing.postmodifiers)),
            dict(fact.predicate.features).get("tense", "present"))


def told_to(text: str, claims) -> tuple | None:
    """Those of ``claims`` that answer a question about what is, by what was told last; ``None``
    when the line is no such question."""
    from debilgi.language.semantic_graph import _answered_by, standing_facts

    asked = read_being(text)
    if len(asked) != 1 or asked[0].clause_kind != "question":
        return None
    held = [(c, replace(c.thought, evidence=(*c.thought.evidence, f"claim:{c.claim_id}")))
            for c in sorted(claims, key=lambda c: c.source_time)]
    stand = standing_places(standing_facts(tuple(t for _, t in held)))
    return tuple(c for c, t in held if t in stand and _answered_by(asked[0], t) is not None)


def asked_whole(turn) -> ClauseThought | None:
    """The one question about what is that a turn (or its words) asks and does nothing else, or
    ``None``."""
    from debilgi.config import thought_being_enabled

    text = turn if isinstance(turn, str) else (
        getattr(turn, "written_prompt", "") or getattr(turn, "prompt", ""))
    asked = read_being(text) if thought_being_enabled() and text else ()
    return asked[0] if len(asked) == 1 and asked[0].clause_kind == "question" and (
        of_being(asked[0]) or to_whom(asked[0])) else None


def asked_by_itself(turn) -> ClauseThought | None:
    """The one whole question of a turn about what is or how two things compare: it leaves
    nothing to what was said before it («Что легче бочки?» right after «Что тяжелее бочки?»)."""
    from debilgi.language.scales import asked_whole as asked_of_order

    return asked_whole(turn) or asked_of_order(turn)


def cause_of_what_is(text: str, claim: ClauseThought) -> bool:
    """Whether a turn asks the cause of just what a claim tells is («Почему мне холодно?»)."""
    from debilgi.language.semantic_graph import proposition_key

    asked = asked_whole(text)
    return asked is not None and asked.focus_role == "cause" and proposition_key(
        replace(asked, clause_kind=claim.clause_kind, focus_role=None, dependencies=tuple(
            d for d in asked.dependencies if d.role != "cause")), signed=False
    ) == proposition_key(claim, signed=False)


def state_alone(text: str, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """What is, told as a reason: «(потому что) холодно» too, which on a line of its own may be
    no more than a word said back."""
    from debilgi.config import thought_being_enabled

    if not thought_being_enabled():
        return ()
    if found := read_being(text, perspective):
        return found
    now = read_being(f"Сейчас {text[:1].lower()}{text[1:]}", perspective)
    if len(now) != 1 or {d.role for d in now[0].dependencies} != {_STATE, "manner"}:
        return ()
    return (replace(now[0], dependencies=tuple(
        d for d in now[0].dependencies if d.role == _STATE)),)


# --- said ------------------------------------------------------------------------------------

def tied(thought: ClauseThought) -> bool:
    """Of what, for whom, from whom a thing is («Фильм о войне»)."""
    return any(d.role == "topic" and d.argument.preposition in _TIES
               for d in thought.dependencies)


def whether(thought: ClauseThought) -> str | None:
    """A yes/no question about what is, as the part of another thought («дома ли Петя», «было ли
    вчера жарко»), or ``None`` when it is none or no words are found."""
    if thought.focus_role is None and to_whom(thought):
        return _said_to_whom(replace(thought, negated=False), "ли")
    if thought.focus_role is not None or not of_being(thought) or said(thought) is None:
        return None
    held = {d.role for d in thought.dependencies}
    be = dict(thought.predicate.features).get("tense", "present") != "present" or (
        "topic" in held and not tied(thought) or thought.predicate.surface == "есть")
    # what is asked about is said first: that it is, how it is, where, else when
    first = "topic" if tied(thought) else "be" if be else next(
        r for r in (_STATE, "location", "manner") if r in held or r == "location")
    return said(replace(thought, focus_role=first), "ли")


def bare(thought: ClauseThought) -> bool:
    """«Дождя не было», «Семья есть»: only that a thing is there or not."""
    from debilgi.config import thought_being_enabled

    return thought_being_enabled() and thought.predicate.lemma == "быть" and (
        thought.predicate_class == "copular") and [d.role for d in thought.dependencies] == [
        "subject"]


def to_whom(thought: ClauseThought) -> bool:
    """«Мне нужна помощь»: what a thing is to someone, said in the short form."""
    from debilgi.config import own_word_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    state = _role(thought, _STATE)
    return own_word_enabled() and state is not None and thought.predicate.lemma == "быть" and {
        d.role for d in thought.dependencies} == {"subject", _STATE, "indirect_object"} and (
            len(thought.dependencies) == 3 and not state.modifiers) and any(
                "ADJS" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(
                    state.head.surface.casefold()))


def _said_to_whom(thought: ClauseThought, after_first: str) -> str | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import realize_argument

    held = {d.role: d.argument for d in thought.dependencies}
    words = {role: realize_argument(held[role], predicate_lemma="быть", role=role)
             for role in ("subject", "indirect_object")}
    tense = dict(thought.predicate.features).get("tense", "present")
    of, told = dict(held["subject"].head.features), held[_STATE].head
    asked = held["subject"].head.lemma
    form = {"number": "plural"} if of.get("number") == "plural" else {
        "number": "singular", "gender": "neuter" if asked == "что" or numbered(held["subject"])
        else "masculine" if asked == "кто" else of.get("gender") or dict(told.features).get(
            "gender")}
    short = DEFAULT_MORPHOLOGY.inflect(told.lemma, form="short_adjective", **form)
    if asked in {"я", "ты", "мы", "вы"} or None in form.values() or not short:
        return None
    be = "" if tense == "present" else DEFAULT_MORPHOLOGY.inflect("быть", tense=tense, **(
        {"person": "third", "number": form["number"]} if tense == "future" else form))
    if be is None or not all(words.values()):
        return None
    words[_STATE] = " ".join(filter(None, ("не" if thought.negated else "", be, short)))
    first = _STATE if after_first else thought.focus_role if (
        thought.clause_kind == "question" and thought.focus_role) else "indirect_object"
    order = [first, *(r for r in (_STATE, "indirect_object", "subject") if r != first)]
    return " ".join(filter(None, (words[order[0]], after_first, *(words[r] for r in order[1:]))))


def said(thought: ClauseThought, after_first: str = "") -> str | None:
    """The words of such a thought without its closing mark, or ``None`` when it is another.
    ``after_first``: a particle that follows what is said first."""
    from debilgi.config import thought_being_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import realize_argument
    from debilgi.language.semantic_graph import called

    if thought.focus_role == "cause":  # «почему тебе грустно»
        rest = said(replace(thought, focus_role=None, dependencies=tuple(
            d for d in thought.dependencies if d.role != "cause")))
        return rest and f"почему {after_first + ' ' if after_first else ''}{rest}"
    roles = [d.role for d in thought.dependencies]
    if to_whom(thought):
        return _said_to_whom(thought, after_first)
    became = thought.predicate.lemma == "стать" and of_being(thought)
    if (not thought_being_enabled() or thought.predicate.lemma != "быть" and not became
            or thought.predicate_class != "copular" or len(set(roles)) != len(roles)
            or not set(roles) <= {"subject", "indirect_object", _STATE, "topic", "location",
                                  "manner"}):
        return None
    held = {d.role: d.argument for d in thought.dependencies}
    thing, state, at = held.get("subject"), held.get(_STATE), held.get("topic")
    tie = at is not None and at.preposition in _TIES
    if tie and (set(roles) != {"subject", "topic"} or thought.negated or (
            dict(thought.predicate.features).get("tense", "present") != "present")):
        return None
    if at is not None and at.preposition != "у" and not tie or state is not None and (
            state.head.part_of_speech != "adverb" or thing is not None) or (
            thing is not None and held.get("indirect_object") is not None and not numbered(
                thing)) or (
            state is None and thing is None):
        return None
    only = bare(thought)

    def put(role: str, argument: ConceptArgument) -> str:
        if role == _STATE:
            return argument.head.surface  # («будет тепло», which is no thing here)
        return realize_argument(argument, predicate_lemma="быть", role=role) or ""

    tense = dict(thought.predicate.features).get("tense", "present")
    asks_thing = thing is not None and thing.head.lemma in {"кто", "что"}
    there = at is not None and not tie or only or thought.predicate.surface in {"есть", "нет"} and (
        thing is not None and "location" in held)  # «в холодильнике есть молоко»
    lacks = thought.negated and not became and there and not asks_thing  # «у Глеба нет машины»
    be = {"present": "нет" if lacks else "есть" if thought.predicate.surface == "есть" else "",
          "past": "было",
          "future": "будет"}[tense]
    if became:
        be = {"past": "стало", "future": "станет"}.get(tense, "")
    if tense != "present" and thing is not None and not lacks:
        of = dict(thing.head.features)
        many = of.get("number") == "plural"
        be = DEFAULT_MORPHOLOGY.inflect("быть", tense=tense, number=(
            "plural" if many else "singular"), **({"person": "third"} if tense == "future" else {
                } if many else {"gender": "masculine" if thing.head.lemma == "кто" else (
                    of.get("gender") or "neuter")})) or be
    if thought.negated and not (lacks and tense == "present"):
        be = f"не {be}".strip()
    if lacks:
        thing = _as_none(thing)
        if thing is None:
            return None
    words = {role: put(role, a) for role, a in held.items() if role != "subject"}
    if thing is not None:
        words["subject"] = put("subject", thing) if not lacks else _phrase(thing)
    words["be"] = be
    if any(not words[r] for r in held):
        return None
    first = thought.focus_role
    if state is not None:
        order = ["manner", "location", "indirect_object", "be", _STATE]
    elif only or tie or at is not None and thing is not None and not lacks and (
            be != "есть" and called(thing.head)):  # («Глеб у реки»: no one has him there)
        order = ["subject", "be", "topic", "location", "manner"]
    elif "indirect_object" in held:
        order = ["indirect_object", "manner", "be", "subject"]  # «Тебе 25 лет»
    elif there:
        order = ["manner", "topic", "location", "be", "subject"]
    else:
        order = ["subject", "manner", "be", "location"] if "location" in held else [
            "subject", "be", "manner"]
    if first in order:
        order = [first, *(r for r in order if r != first)]
        if at is not None and not tie and first == "subject":
            order = ["subject", "be", "topic", "location", "manner"]
    found = [words[r] for r in order if words.get(r)]
    return " ".join([*found[:1], *([after_first] if after_first else []), *found[1:]])


def _as_none(thing: ConceptArgument) -> ConceptArgument | None:
    """The thing in the form that says it is not there («машины»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def turned(word: ConceptLexeme) -> ConceptLexeme | None:
        of = dict(word.features)
        form = {k: of[k] for k in ("number", "gender", "animacy") if of.get(k)}
        if word.part_of_speech == "noun":
            form = {k: v for k, v in form.items() if k == "number"}
        surface = DEFAULT_MORPHOLOGY.inflect(word.lemma, case="genitive", **form)
        return surface and replace(word, surface=surface)

    head, qualities = turned(thing.head), [turned(m) for m in thing.modifiers]
    if head is None or None in qualities:
        return None
    return replace(thing, head=head, modifiers=tuple(qualities), grammatical_case="genitive")


def _phrase(thing: ConceptArgument) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.semantic_graph import called

    whose = [DEFAULT_MORPHOLOGY.inflect(m.lemma, case="genitive", number=dict(
        m.features).get("number")) or m.surface for m in thing.postmodifiers]
    head = thing.head.surface
    return " ".join((*(m.surface for m in thing.modifiers), (
        head[:1].upper() + head[1:] if called(thing.head) else head), *whose))
