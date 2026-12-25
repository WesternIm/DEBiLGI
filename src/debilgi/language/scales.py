"""Things put in order: what is more, what is less, and what follows (``DEBILGI_THOUGHT_SCALES``).

«Аня выше Оли» puts two on the scale of one quality; «Вася весит 95 килограммов» puts one on the
scale of a doing at a number. Nothing here knows a quality, a doing or a unit by name: a quality is
whatever stands in the comparative form, a unit is the word a number counts. What is true of every
order is all that is written here: of A over B and B over C, A is over C; B is then not over A; of
two numbers of one unit one is greater. A circle («А выше Б», «Б выше А») orders nobody in it.

Two scales are tied only by what was told: «младше» runs against «старше», and «тяжелее» along
the number people weigh, once two pairs were told on both and none speaks against; what is taken
over such a tie is a guess.

``read_ordered`` reads a line only when all of it is a comparison or a number told of something;
any word left over, and the line is left to the other readers.
"""

from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.time_spans import _UNITS

COMPARATIVE = ("degree", "comparative")
ORDERED = "ordered"  # the mark of a thought that follows from an order
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_ENDS = {".", "!", "?", "…"}
_DASHES = {"—", "–", "-", "−"}
# That more is «больше» and less is «меньше» is what these two words mean; no other quality is
# known by name.
_WAY = {"большой": 1, "маленький": -1}
_AS_HEARD = (("indeclinable", "true"),)  # «20 лет», «100 км/ч»: said in the form it was heard in
_ASKED = frozenset({"кто", "что", "сколько"})
_ALL, _MOST = "весь", "самый"  # over everyone: «выше всех», «самый высокий»


# --- reading ---------------------------------------------------------------------------------

class _Line:
    """The words of one clause, each with every reading the dictionary has for it."""

    def __init__(self, tokens, perspective: str, asked: bool, structure,
                 large: frozenset[int]) -> None:
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        self.tokens, self.perspective = tokens, perspective
        self.asked, self.structure = asked, structure
        self.large = large  # the tokens written with a capital letter
        self.readings = [DEFAULT_MORPHOLOGY.parse_word(t.surface) for t in tokens]

    def word(self, i: int) -> str:
        return self.tokens[i].surface.casefold() if i < len(self.tokens) else ""

    def lexeme(self, i: int, reading) -> ConceptLexeme:
        from debilgi.language.semantic_graph import _lexeme

        token = self.tokens[i]
        features = tuple((k, v) for k, v in reading.features().items() if v)
        if token.part_of_speech != "pronoun" or reading.part_of_speech != "pronoun":
            token = replace(token, lemma=reading.lemma, part_of_speech=reading.part_of_speech,
                            grammatical_features=features,
                            grammemes=tuple(sorted(reading.grammemes)))
        return _lexeme(token, self.perspective)

    def reading(self, i: int, wanted):
        if i >= len(self.tokens):
            return None
        fit = [r for r in self.readings[i] if wanted(r)]
        if len(fit) > 1 and self.tokens[i].index in self.large:
            return max(fit, key=_as_name)  # (the first of equals)
        return fit[0] if fit else None

    def thing(self, i: int, case: str):
        """Qualities, one thing in ``case`` and whose it is → (argument, next)."""
        qualities = []
        while (r := self.reading(i, lambda r: r.part_of_speech in {"adjective", "participle"}
                                 and r.features().get("case") == case
                                 and "COMP" not in r.grammemes)) and self.thing_at(i, case) is None:
            qualities.append(self.lexeme(i, r))
            i += 1
        head = self.thing_at(i, case)
        if head is None:
            return None
        lexeme, i, whose = self.lexeme(i, head), i + 1, []
        while head.part_of_speech == "noun" and self.compared(i) is None and (
                r := self.thing_at(i, "genitive")) is not None and r.part_of_speech == "noun" and (
                    # («собака Макс» names the dog, it is not some Макса's)
                    self.tokens[i].index not in self.large or not self._as_called(i)):
            whose.append(self.lexeme(i, r))
            i += 1
        return ConceptArgument(lexeme, tuple(qualities), grammatical_case=case,
                               postmodifiers=tuple(whose)), i

    def _as_called(self, i: int) -> bool:
        """The word stands in the form a name is given in («Макс», not «Макса»)."""
        word = self.word(i)
        return self.reading(i, lambda r: r.case == "nominative" and r.lemma == word) is not None

    def thing_at(self, i: int, case: str):
        """The word at ``i`` as a thing in ``case``: one the dictionary knows and first of all
        takes for a thing («в» and «ровно» are none), or a name («выше Коли»)."""
        large = i < len(self.tokens) and self.tokens[i].index in self.large
        if large and (name := self.reading(i, lambda r: "Name" in r.grammemes and (
                r.part_of_speech == "noun" and r.features().get("case") == case))) is not None:
            return name
        if large and case != "nominative" and i and self.word(i)[-1:] not in "аеёийоуыэюя" and (
                self.tokens[i - 1].part_of_speech == "preposition") and all(
                    # («у Аружан»: a name with one form for all)
                    r.part_of_speech == "noun" and r.case == "nominative" and (
                        r.number != "plural") for r in self.readings[i]):
            return next((replace(r, case=case, grammemes=r.grammemes | {"Fixd"})
                         for r in self.readings[i]), None)
        reads = self.readings[i] if i < len(self.readings) else ()
        if reads and len(self.tokens) <= 5 and self._new(i) and any(
                self.compared(n) is not None for n in range(1, len(self.tokens))):
            # («Кляпс тяжелее дрюма.»: nothing else is said, so the new words are the things)
            word = self.word(i)
            return self.reading(i, lambda r: r.part_of_speech == "noun" and (
                r.features().get("case") == case)) or (replace(
                    reads[0], part_of_speech="noun", lemma=word, case=case, number="singular")
                    if case == "nominative" else None)
        if not reads or reads[0].part_of_speech not in {"noun", "pronoun", "adjective"}:
            return None

        def fits(r) -> bool:
            return r.part_of_speech in {"noun", "pronoun"} and r.features().get("case") == case

        found = self.reading(i, lambda r: fits(r) and (large or r.is_known and r.score >= 0.1))
        if found is None and sum(r.score for r in reads if fits(r) and r.is_known
                                 and r.part_of_speech == "noun") >= 0.1:
            # («где кит?»: names nobody meant here share out what the word is)
            return self.reading(i, lambda r: fits(r) and r.is_known and not (
                r.grammemes & {"Name", "Surn", "Patr"}))
        return found

    def _new(self, i: int) -> bool:
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        return self.word(i).isalpha() and len(self.word(i)) > 2 and not (
            DEFAULT_MORPHOLOGY.knows(self.word(i)))

    def compared(self, i: int) -> ConceptLexeme | None:
        """The word at ``i`` as a quality in the comparative form."""
        # («уже» is hardly ever «narrower», «побольше чеснока» compares with nothing)
        r = self.reading(i, lambda r: "COMP" in r.grammemes and "Cmp2" not in r.grammemes
                         and r.score >= 0.15)
        if r is None:
            return None
        word = self.word(i)
        return ConceptLexeme(_quality(r.lemma), word, "adjective", (COMPARATIVE,))

    def amount(self, i: int):
        """A number and what it counts → (argument, next). «км/ч» is one unit."""
        if not _NUMBER.fullmatch(self.word(i)):
            return None
        number, i = self.word(i), i + 1
        unit = self.word(i)
        if not unit[:1].isalpha():
            return None
        if re.search("[аеёиоуыэюя]", unit):
            r = self.reading(i, lambda r: r.part_of_speech == "noun" and r.is_known
                             and r.corrected_form is None and (r.case, r.number) in _counted_as(
                                 number))
            if r is None or self.readings[i][0].part_of_speech != "noun":
                return None  # «ёлки 3 посмотрел», «11 класс»
            lemma = r.lemma
        else:
            lemma = unit  # «кг», «см»: shortened
        i += 1
        while self.word(i) == "/" and self.word(i + 1)[:1].isalpha():
            unit = lemma = f"{unit}/{self.word(i + 1)}"
            i += 2
        return ConceptArgument(
            ConceptLexeme(lemma, unit, "noun", _AS_HEARD),
            (ConceptLexeme(number, number, "number"),), grammatical_case="nominative"), i

    def standard(self, i: int):
        """What it is compared with, to the end of the clause: «Оли», «чем Оля»."""
        marker = None
        if self.word(i) == "," and self.word(i + 1) == "чем":
            i += 1
        if self.word(i) == "чем":
            marker, i = "чем", i + 1
        if (every := self.reading(i, lambda r: r.lemma == _ALL)) is not None and (
                i + 1 == len(self.tokens)):
            return ConceptArgument(replace(self.lexeme(i, every), part_of_speech="pronoun"),
                                   preposition=marker, grammatical_case="genitive")
        if marker is None and (amount := self.amount(i)) is not None:  # «больше 1000 рублей»
            return replace(amount[0], grammatical_case="genitive") if (
                amount[1] == len(self.tokens)) else None
        found = self.thing(i, "nominative" if marker else "genitive")
        if found is None or found[1] != len(self.tokens):
            return None
        return _against(found[0]) if marker else found[0]

    def told(self, predicate, dependencies, negated=False, kind="copular") -> ClauseThought:
        asked = next((d.role for d in dependencies if self.asked and (
            d.argument.head.lemma in _ASKED or any(
                m.lemma in _ASKED for m in d.argument.modifiers))), None)
        return ClauseThought(
            predicate, tuple(dependencies), negated=negated, confidence=0.86,
            clause_kind="question" if self.asked else "statement", focus_role=asked,
            predicate_class=kind, semantic_time=self.structure.clauses[0].semantic_time,
            parser_version=self.structure.parser_version,
            source_event_id=self.structure.source_event_id)


def _counted_as(number: str) -> set[tuple[str, str]]:
    """The forms a thing takes after a number: «1 год», «2 года», «5 лет», «2,5 года»."""
    if not number.isdigit():
        return {("genitive", "singular")}
    last, teen = int(number) % 10, 10 < int(number) % 100 < 20
    if last == 1 and not teen:
        return {("nominative", "singular"), ("accusative", "singular")}
    return {("genitive", "singular" if last in {2, 3, 4} and not teen else "plural")}


def _as_name(reading) -> tuple:
    """Of «Ани» read as «Ани», «Ана» or «Аня», the likeliest: a name that changes its form and
    is first of all a name."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if "Name" not in reading.grammemes:
        return (0, 0, 0)
    own = DEFAULT_MORPHOLOGY.parse_word(reading.lemma)[:1]
    # (one is named, not several: «старше Айгуль» is not of many «Айгуля»)
    return (1 + (reading.number != "plural"), int("Fixd" not in reading.grammemes),
            int(bool(own) and "Name" in own[0].grammemes and own[0].lemma == reading.lemma))


def _quality(lemma: str) -> str:
    """«высоко» and «высокий» are one quality."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if lemma.endswith("о"):
        for end in ("ый", "ий", "ой"):
            if any(r.part_of_speech == "adjective" and r.is_known
                   for r in DEFAULT_MORPHOLOGY.parse_word(lemma[:-1] + end)):
                return lemma[:-1] + end
    return lemma


def _parts(tokens) -> list[tuple[list, bool]]:
    """The clauses of a line, each with whether its sentence asks: a sentence ends at its mark,
    and a comma with «и», «а», «но» opens another clause in it, the last of which it asks."""
    parts, clauses, now = [], [], []
    for t in tokens:
        if t.surface in _ENDS:
            clauses += [now] if now else []
            parts += [(clause, t.surface == "?" and clause is clauses[-1]) for clause in clauses]
            clauses, now = [], []
        elif t.surface.casefold() in {"а", "но", "и"} and (not now or now[-1].surface == ","):
            clauses += [now[:-1]] if now[:-1] else []
            now = []
        elif t.surface == "," and len(now) == 1 and now[0].surface.casefold() in {"нет", "да"}:
            now = []  # («Нет, у меня два кота»: an answer to something before)
        else:
            now.append(t)
    clauses += [now] if now else []
    return parts + [(clause, False) for clause in clauses]


def _against(thing: ConceptArgument) -> ConceptArgument:
    """«(старше,) чем Оля» as «(старше) Оли»: one comparison said in two ways."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    of = dict(thing.head.features)
    form = None if thing.modifiers else DEFAULT_MORPHOLOGY.inflect(
        thing.head.lemma, case="genitive", **{
            k: of[k] for k in ("number", "gender") if of.get(k)})
    if not form:
        return replace(thing, preposition="чем")
    return replace(thing, preposition=None, grammatical_case="genitive", head=replace(
        thing.head, surface=form, features=tuple(
            (k, "genitive" if k == "case" else v) for k, v in thing.head.features)))


def read_ordered(line, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """The comparisons and numbers of a line (its words, or as the parser read it) that holds
    nothing else, or ``()``."""
    from debilgi.language.structured_utterance import analyze_structured_utterance

    text = line if isinstance(line, str) else line.text
    if not any(ch.isdigit() for ch in text) and not re.match(
            r"\W*(сколько|как(ой|ая|ое|ие|ов|ова|ово|овы))\b", text.casefold()) and (
            not _may_compare(text)) and "самы" not in text.casefold() and (
            "самая" not in text.casefold()) and "самое" not in text.casefold():
        return ()
    from debilgi.language.semantic_graph import _guess_read

    if _guess_read(text):
        return ()  # «скорее всего» compares nothing
    if either := re.fullmatch(r"(?i)\s*(?:кто|что|как(?:ой|ая|ое|ие))\s+([^\W\d_]+),?\s*[—–:-]?\s*"
                              r"([^,?]+?)\s+или\s+([^,?]+?)\s*\?\s*", text):
        # «Что глубже, река или озеро?»: each of the two is offered against the other
        how, one, other = either.groups()
        each = [read_ordered(f"{a[:1].upper()}{a[1:]} {how}, чем {b}?", perspective)
                for a, b in ((one, other), (other, one))]
        return tuple(replace(t[0], evidence=(*t[0].evidence, "alternative")) for t in each) if (
            all(len(t) == 1 for t in each)) else ()
    structure = analyze_structured_utterance(text) if isinstance(line, str) else line
    large = _written_large(structure)
    found = []
    for tokens, asked in _parts(structure.tokens):
        line = _Line(tokens, perspective, asked, structure, large)
        read = _meant(line) or _most(line) or _offered(line) or _asked_measure(line) or _compared(
            line) or _counted(line)
        if not read and found and line.compared(0) is not None:
            read = _compared(line, _places(found[-1])["subject"])
        if not read:
            return ()
        found.extend(read)
    from debilgi.language.line_core import things_not_names

    return tuple(things_not_names(t, text) for t in found)  # («больше кита»: no one named so)


def _written_large(structure) -> frozenset[int]:
    """The tokens written with a capital letter (a token keeps its word in small ones)."""
    text, large, at = structure.text, set(), 0
    for t in structure.tokens:
        found_at = text.casefold().find(t.surface.casefold(), at)
        if found_at >= 0:
            at = found_at + len(t.surface)
            if text[found_at:found_at + 1].isupper():
                large.add(t.index)
    return frozenset(large)


def lemmas_of(text: str) -> list[str]:
    """The first dictionary form of each word of a line."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return [DEFAULT_MORPHOLOGY.parse_word(w)[0].lemma for w in re.findall(r"[^\W\d_]+", text)]


def asked_whole(turn) -> ClauseThought | None:
    """The one question a turn asks that compares, or asks what a thing has become."""
    from debilgi.config import thought_scales_enabled
    from debilgi.language.together import read_together

    text = turn if isinstance(turn, str) else (
        getattr(turn, "written_prompt", "") or getattr(turn, "prompt", ""))
    if not text or not thought_scales_enabled():
        return None
    asked = read_ordered(text) or read_together(text)
    return asked[0] if len(asked) == 1 and asked[0].clause_kind == "question" else None


def _may_compare(text: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any("COMP" in r.grammemes for w in re.findall(r"[^\W\d_]+", text)
               for r in DEFAULT_MORPHOLOGY.parse_word(w))


def _meant(line: _Line) -> tuple[ClauseThought, ...]:
    """«Выше — это больше», «ниже значит меньше?»: which way a quality runs along the numbers."""
    one, i = line.compared(0), 1
    i += line.word(i) in _DASHES
    i += line.word(i) in {"это", "значит"}
    other = line.compared(i)
    if one is None or other is None or i == 1 or i + 1 != len(line.tokens):
        return ()
    return (line.told(ConceptLexeme("быть", "—", "verb", (("tense", "present"),)), (
        SemanticDependency("subject", ConceptArgument(one, grammatical_case="nominative")),
        SemanticDependency("predicate_complement", ConceptArgument(
            other, grammatical_case="nominative")))),)


def _along_numbers(quality: str, facts) -> int:
    """1 when more of the quality is a greater number, -1 when a lesser one, 0 when not known.

    Known by name only of «больше» and «меньше»; of any other quality it is learned, by being told
    («выше — это больше») or from what was told both ways («120 градусов» and «выше 100»).
    """
    if quality in _WAY:
        return _WAY[quality]
    told, shown = set(), set()
    for fact in facts:
        if fact.clause_kind != "statement" or fact.negated or "guess" in fact.evidence:
            continue
        held = _places(fact)
        one, other = held.get("subject"), held.get("predicate_complement")
        if one is not None and other is not None and COMPARATIVE in one.head.features and (
                COMPARATIVE in other.head.features):
            for a, b in ((one, other), (other, one)):
                if a.head.lemma == quality and b.head.lemma in _WAY:
                    told.add(_WAY[b.head.lemma])
            continue
        scale = _scale(fact)
        if scale is None or scale[1] != quality or not {"subject", "comparison"} <= set(held) or (
                limit := _number(held["comparison"])) is None:
            continue
        for value, _ in _told_values(held["subject"], fact, held["comparison"], facts):
            if value != limit:
                shown.add(1 if value > limit else -1)
    found = told or shown
    return found.pop() if len(found) == 1 else 0


def _most(line: _Line) -> tuple[ClauseThought, ...]:
    """«Кто самый старший?», «Аня (не) самая высокая»: a quality over all, and nothing else."""
    start = _start(line)
    if start is None:
        return ()
    who, i = start
    negated = line.word(i) == "не"
    i += negated
    most = line.reading(i, lambda r: r.lemma == _MOST and "ADJF" in r.grammemes
                        and r.features().get("case") == "nominative")
    quality = line.reading(i + 1, lambda r: "ADJF" in r.grammemes and r.features().get(
        "case") == "nominative" and most is not None and r.gender == most.gender)
    if quality is None or i + 2 != len(line.tokens):
        return ()
    be = ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    told = line.told(be, (SemanticDependency("subject", who), SemanticDependency(
        "predicate_complement", ConceptArgument(
            replace(line.lexeme(i + 1, quality), lemma=_quality(quality.lemma)),
            (line.lexeme(i, most),), grammatical_case="nominative"))), negated)
    which = line.asked and any(m.lemma == "какой" for m in who.modifiers)
    return (replace(told, focus_role="subject") if which else told,)


def _offered(line: _Line) -> tuple[ClauseThought, ...]:
    """«Кто выше: Аня или Катя?»: asked of each against the other."""
    words = [line.word(i) for i in range(len(line.tokens))]
    if not line.asked or words.count("или") != 1 or words[0] not in _ASKED:
        return ()
    cut = next((i for i, w in enumerate(words) if w in {":", ","} | _DASHES), None)
    if cut is None or cut + 1 >= len(words):
        return ()
    one = line.thing(cut + 1, "nominative")
    other = line.thing(one[1] + 1, "nominative") if one and line.word(one[1]) == "или" else None
    if other is None or other[1] != len(words):
        return ()
    asked = _compared(_Line(
        line.tokens[:cut], line.perspective, True, line.structure, line.large))
    if len(asked) != 1 or any(d.role == "comparison" for d in asked[0].dependencies):
        return ()

    def against(a, b):
        return replace(asked[0], focus_role=None, evidence=("alternative",), dependencies=(
            *(SemanticDependency("subject", a) if d.role == "subject" else d
              for d in asked[0].dependencies),
            SemanticDependency("comparison", replace(b, grammatical_case="genitive"),
                               head=_governed(asked[0]))))

    return against(one[0], other[0]), against(other[0], one[0])


def _governed(thought: ClauseThought) -> str:
    return "predicate_complement" if thought.predicate_class == "copular" else "manner"


def _start(line: _Line):
    """Who or what the clause is about → (argument, next)."""
    if line.asked and line.word(0) in {"кто", "что"}:
        word = line.word(0)
        return ConceptArgument(ConceptLexeme(word, word, "pronoun", (
            ("case", "nominative"),)), grammatical_case="nominative"), 1
    return line.thing(0, "nominative")


def _compared(line: _Line, before: ConceptArgument | None = None) -> tuple[ClauseThought, ...]:
    """«Аня (не) (намного) выше Оли», «Поезд едет быстрее автобуса», «Кто весит больше?»; of the
    one spoken of ``before`` where the clause names none («…, но медленнее самолёта»)."""
    start = _start(line) if before is None else (before, 0)
    if start is None:
        return ()
    subject, i = start
    negated = line.word(i) == "не"
    i += negated
    verb = line.reading(i, lambda r: r.part_of_speech == "verb" and "VERB" in r.grammemes)
    kind, predicate = "copular", ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    if verb is not None and line.compared(i) is None:
        predicate = line.lexeme(i, verb)
        kind = "copular" if verb.lemma == "быть" else "lexical"
        i += 1
    far = ()
    if line.compared(i) is None and line.compared(i + 1) is not None and line.reading(
            i, lambda r: r.part_of_speech == "adverb") is not None:
        far, i = (ConceptLexeme(line.word(i), line.word(i), "adverb"),), i + 1
    quality = line.compared(i)
    if quality is None:
        return ()
    if quality.lemma == "большой" and kind == "copular" and verb is None and line.asked and (
            i + 1 == len(line.tokens)):
        return ()  # «Кто больше?»: of what, it does not say
    i += 1
    role = "predicate_complement" if kind == "copular" else "manner"
    told = [SemanticDependency("subject", subject), SemanticDependency(
        role, ConceptArgument(quality, far, grammatical_case="nominative"))]
    if i < len(line.tokens):
        standard = line.standard(i)
        if standard is None or standard.head.lemma in _UNITS and not standard.postmodifiers:
            return ()  # «проработал больше года» compares with no thing
        told.append(SemanticDependency("comparison", standard, head=role))
    elif not line.asked or subject.head.lemma != "кто":
        return ()  # «Стало лучше», «а что дальше?»: compared with nothing
    return (line.told(predicate, told, negated, kind),)


def _asked_measure(line: _Line) -> tuple[ClauseThought, ...]:
    """«Какой рост у Ани?», «Какая скорость поезда?»: the measure with whose it is."""
    if not line.asked or (asked := line.reading(0, lambda r: r.lemma in {
            "какой", "каков"})) is None:
        return ()
    measure = line.thing(1, "nominative")
    if measure is None or measure[0].modifiers or not _agree(asked, measure[0].head):
        return ()  # («Какой марки машина?» asks of the car)
    what, i = measure
    if line.word(i) == "у" and not what.postmodifiers:
        whose = line.thing(i + 1, "genitive")
        if whose is None or whose[0].modifiers or whose[0].head.participant_ref or (
                whose[0].head.part_of_speech != "noun"):
            return ()
        what, i = replace(what, postmodifiers=(
            whose[0].head, *whose[0].postmodifiers)), whose[1]
    if i != len(line.tokens) or not what.postmodifiers:
        return ()
    be = ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    return (replace(line.told(be, (SemanticDependency("subject", what), SemanticDependency(
        "predicate_complement", ConceptArgument(line.lexeme(0, asked),
                                                grammatical_case="nominative")))),
        focus_role="predicate_complement"),)


def _agree(asked, head: ConceptLexeme) -> bool:
    of = dict(head.features)
    return asked.number == of.get("number") and (
        asked.number == "plural" or asked.gender == of.get("gender"))


def _counted(line: _Line) -> tuple[ClauseThought, ...]:
    """«Рост Ани 170 см», «Скорость поезда равна 100 км/ч», «Вася весит 95 кг», «Ане 20 лет»,
    «Сколько лет Ане?»"""
    be = ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    asks = line.asked and line.word(0) == "сколько"
    if asks:
        def counted(i: int):
            return line.reading(i, lambda r: r.part_of_speech == "noun"
                                and r.features().get("case") == "genitive")

        last = len(line.tokens) - 1  # «Сколько лет Ане?», «Сколько мне лет?»
        at, whose = (1, line.thing(2, "dative")) if counted(1) else (last, line.thing(1, "dative"))
        unit = counted(at)
        if unit is None or whose is None or whose[1] != (last + 1 if at == 1 else last):
            return ()
        many = ConceptArgument(
            ConceptLexeme(unit.lemma, line.word(at), "noun", _AS_HEARD),
            (ConceptLexeme("сколько", "сколько", "number"),),
            grammatical_case="nominative")
        return (line.told(be, (SemanticDependency("subject", many),
                               SemanticDependency("indirect_object", whose[0]))),)
    for case, role in (("dative", "indirect_object"), ("nominative", "subject")):
        thing = line.thing(0, case)
        if thing is None:
            continue
        of, i = thing
        doing = line.reading(i, lambda r: r.part_of_speech == "verb" and "VERB" in r.grammemes)
        if role == "subject" and doing is not None and doing.lemma != "быть" and (
                amount := line.amount(i + 1)) and amount[1] == len(line.tokens):
            return (line.told(line.lexeme(i, doing), (
                SemanticDependency(role, of), SemanticDependency("direct_object", replace(
                    amount[0], grammatical_case="genitive"))), kind="lexical"),)
        if role == "subject" and (line.word(i) in _DASHES or line.reading(
                i, lambda r: r.lemma == "равный" and "ADJS" in r.grammemes) is not None):
            i += 1
        amount = line.amount(i)
        if amount is None or amount[1] != len(line.tokens):
            continue
        if role == "subject" and dict(of.head.features).get("animacy") != "inanimate":
            continue  # «Никита 5 лет», «Я 189 ростом»: of whom, not what of them
        return (line.told(be, (
            (SemanticDependency("subject", amount[0]), SemanticDependency(role, of))
            if role == "indirect_object" else
            (SemanticDependency(role, of), SemanticDependency("predicate_complement", amount[0]))
        )),)
    return ()


# --- order -----------------------------------------------------------------------------------

def _who(argument: ConceptArgument) -> tuple:
    return (argument.head.lemma, tuple(sorted(m.lemma for m in argument.modifiers)),
            tuple(m.lemma for m in argument.postmodifiers))


def _places(thought: ClauseThought) -> dict:
    return {d.role: d.argument for d in thought.dependencies}


def _scale(thought: ClauseThought):
    """The scale a comparison speaks of: the quality, and the doing it is a quality of."""
    held = _places(thought)
    if thought.predicate.lemma == "стать" and "comparison" not in held:
        return None  # «вода стала теплее»: than it was (``together``)
    if "subject" in held and COMPARATIVE in held["subject"].head.features:
        return None  # «выше — это больше»: a word about words
    for role in ("predicate_complement", "manner"):
        a = held.get(role)
        if a is None:
            continue
        most = role == "predicate_complement" and any(m.lemma == _MOST for m in a.modifiers)
        quality = a.head.lemma if a.head.part_of_speech != "noun" else next((
            m.lemma for m in a.modifiers if m.lemma != _MOST
            and m.part_of_speech == "adjective"), None)  # «самая высокая гора»
        if quality and (most or COMPARATIVE in a.head.features):
            return (thought.predicate.lemma, quality, dict(
                thought.predicate.features).get("tense", "present"))
    return None


def compares(thought: ClauseThought) -> bool:
    """Whether a thought puts one over another, or over all."""
    return _scale(thought) is not None


def _top(thought: ClauseThought) -> tuple | None:
    """Of what kind, and where, one is told or asked to be over all: «самая высокая гора»,
    «выше всех в классе» → (kind, place); ``None`` when no such thing is said."""
    held = _places(thought)
    if _scale(thought) is None or set(held) - {
            "subject", "predicate_complement", "manner", "comparison", "location"}:
        return None
    what, who = held.get("predicate_complement"), held.get("subject")
    if not ("comparison" in held and held["comparison"].head.lemma == _ALL or what is not None
            and any(m.lemma == _MOST for m in what.modifiers)):
        return None
    kind = what.head.lemma if what is not None and what.head.part_of_speech == "noun" else (
        who.head.lemma if who is not None and any(m.lemma == "какой" for m in who.modifiers)
        else None)
    return kind, _who(held["location"]) if "location" in held else None


def _told_top(question: ClauseThought, scale, facts) -> tuple:
    """What one told to be over all («Аня самая высокая») says to a question on that scale:
    who it is, and, as a guess, that he is over anyone else named."""
    held, asked = _places(question), _top(question)
    told = [(f, _top(f)) for f in facts if f.clause_kind == "statement" and not f.negated
            and _scale(f) == scale and _top(f) is not None and "subject" in _places(f)]
    if asked is None:
        one, other = held["subject"], held.get("comparison")
        for fact, (kind, place) in reversed(told):
            top = _who(_places(fact)["subject"])
            if kind is not None or place is not None or other is None:
                continue  # of a class or a kind: whether the one asked of is there is not known
            if top in {_who(one), _who(other)} and _who(one) != _who(other):
                return (_made(question, one, other, top != _who(one), (fact,), True),)
        return ()
    for fact, top in reversed(told):  # the one told last
        if top != asked:
            continue
        subject = _places(fact)["subject"]
        if question.focus_role is None and _who(subject) != _who(held["subject"]):
            return (_made(question, held["subject"], held.get("comparison"), True, (fact,),
                          False),)
        return (_made(question, subject, held.get("comparison"), False, (fact,), False),)
    return ()


def _number(argument: ConceptArgument) -> Fraction | None:
    """The number an amount holds: 1000 of «1000 рублей»."""
    numbers = [m.surface for m in argument.modifiers if _NUMBER.fullmatch(m.surface)]
    return Fraction(numbers[0].replace(",", ".")) if len(numbers) == len(
        argument.modifiers) == 1 else None


def _told_values(who: ConceptArgument, shape: ClauseThought, limit: ConceptArgument, facts):
    """(number, fact) told of a thing by the same doing and in the same units, the last first."""
    for fact in reversed(facts):
        theirs = _places(fact)
        told = theirs.get("predicate_complement" if shape.predicate_class == "copular"
                          else "direct_object")
        if (told is None or fact.clause_kind != "statement" or fact.negated or set(theirs) - {
                "subject"} != {r for r, a in theirs.items() if a is told}
                or fact.predicate.lemma != shape.predicate.lemma
                or told.head.lemma != limit.head.lemma or "subject" not in theirs
                or _who(theirs["subject"]) != _who(who)
                or (value := _number(told)) is None):
            continue
        yield value, fact


def _against_amount(question: ClauseThought, facts) -> tuple[ClauseThought, ...]:
    """«Сумма больше 1000 рублей?» by the number told last of the same thing."""
    held, scale = _places(question), _scale(question)
    limit = held["comparison"]
    if "subject" not in held or not (way := _along_numbers(scale[1], facts)):
        return ()
    for value, fact in _told_values(held["subject"], question, limit, facts):
        over = (value - _number(limit)) * way > 0
        return (_made(question, held["subject"], limit, not over, (fact,), False),)
    return ()


def _measured(thought: ClauseThought):
    """(scale, holder, value, measure) of a number told: «Вася весит 95 кг», «Рост Ани 170 см»
    (the measure «рост Ани» stands on the scale too)."""
    held = _places(thought)
    for role, a in held.items():
        numbers = [m.surface for m in a.modifiers if _NUMBER.fullmatch(m.surface)]
        if len(numbers) != 1 or len(a.modifiers) != 1:
            continue
        value, unit = Fraction(numbers[0].replace(",", ".")), a.head.lemma
        others = {r for r in held if r != role}
        if role == "subject" and others == {"indirect_object"}:
            return (thought.predicate.lemma, role, unit), held["indirect_object"], value, None
        if others != {"subject"}:
            return None
        subject = held["subject"]
        if thought.predicate_class == "copular" and len(subject.postmodifiers) == 1:
            # «Рост Ани»: the measure is рост, the one measured is Аня
            holder = ConceptArgument(replace(subject.postmodifiers[0]),
                                     grammatical_case="genitive")
            return (subject.head.lemma, role, unit), holder, value, subject
        if thought.predicate_class != "copular":
            return (thought.predicate.lemma, role, unit), subject, value, None
    return None


class _Order:
    """One scale: who was told to be over whom, and on what records."""

    def __init__(self) -> None:
        self.over: dict = {}  # who → {whom: (strictly, records)}
        self.names: dict = {}

    def put(self, a, b, strictly: bool, records: tuple) -> None:
        one, other = _who(a), _who(b)
        self.names.setdefault(one, a)
        self.names.setdefault(other, b)
        known = self.over.setdefault(one, {}).get(other)
        if known is None or strictly and not known[0]:
            self.over[one][other] = (strictly, records)

    def pairs(self) -> dict:
        """(who, whom) → (records, strictly), for all that follows; nobody in a circle is over
        another. Not strictly: he is not under them, and no more is known."""
        reached: dict = {}
        for start in self.over:
            best = {start: (False, ())}
            frontier = [start]
            while frontier:
                following = []
                for at in frontier:
                    strictly, records = best[at]
                    for to, (strict, more) in self.over.get(at, {}).items():
                        now = strictly or strict, tuple(dict.fromkeys((*records, *more)))
                        if to not in best or now[0] and not best[to][0]:
                            best[to] = now
                            following.append(to)
                frontier = following
            reached[start] = best
        found = {(a, b): (records, strictly) for a, best in reached.items()
                 for b, (strictly, records) in best.items() if a != b}
        return {(a, b): told for (a, b), told in found.items() if (b, a) not in found}


def _same_way(scale: tuple) -> tuple[tuple, int]:
    """«меньше» stands on the scale of «больше», the other way round."""
    way = _WAY.get(scale[1], 1)
    if way < 0:
        return (scale[0], "большой", scale[2]), way
    from debilgi.config import thought_asking_enabled

    if thought_asking_enabled() and scale[1] not in _WAY:
        from debilgi.language.views import opposite

        # («младше» was shown to be «старше» seen from the other end)
        if (other := opposite(scale[1])) is not None and other < scale[1]:
            return (scale[0], other, scale[2]), -1
    return scale, way


def _orders(facts) -> dict:
    """Every scale of what was told."""
    orders: dict = {}
    numbers: dict = {}
    for fact in facts:
        if fact.clause_kind != "statement" or any(e.startswith("rule:") for e in fact.evidence):
            continue
        held, scale = _places(fact), _scale(fact)
        if scale is not None and {"subject", "comparison"} <= set(held) and (
                held["comparison"].head.lemma != _ALL and _number(held["comparison"]) is None):
            scale, way = _same_way(scale)
            a, b = (held["subject"], held["comparison"])[::way]
            orders.setdefault(scale, _Order()).put(
                *((b, a, False) if fact.negated else (a, b, True)), (fact,))
        elif not fact.negated and (told := _measured(fact)) is not None:
            of, holder, value, measure = told
            numbers.setdefault(("number", *of), {})[_who(holder)] = (holder, value, fact)
            if measure is not None:
                numbers.setdefault(("measure", *of), {})[_who(measure)] = (measure, value, fact)
    for scale, held in numbers.items():
        order = orders.setdefault(scale, _Order())
        every = list(held.values())
        for a, x, one in every:
            for b, y, other in every:
                if x > y:
                    order.put(a, b, True, (one, other))
    return orders


def _tied(scale, pairs: dict) -> dict:
    """Scales that run along (1) or against (-1) this one: two pairs told on both the same way,
    none the other way."""
    along: dict = {}
    for other, theirs in pairs.items():
        if other == scale:
            continue
        mine = [p for p, (_, strictly) in pairs[scale].items() if strictly]
        same = sum(p in theirs for p in mine)
        turned = sum((b, a) in theirs for a, b in mine)
        if same >= 2 and not turned:
            along[other] = 1
        elif turned >= 2 and not same:
            along[other] = -1
    return along


def against_one(question: ClauseThought) -> bool | None:
    """Whether a question that compares names whom with («выше Кати?»), or asks who is over all
    («Кто выше?», «выше всех»); None when it compares nothing."""
    if _scale(question) is None:
        return None
    standard = _places(question).get("comparison")
    return standard is not None and standard.head.lemma != _ALL


def standing(facts) -> tuple:
    """Without what a later word turned round: «Петя старше Васи», later «Вася старше Пети».
    ``facts`` come in the order they were told."""
    last: dict = {}
    for i, fact in enumerate(facts):
        held, scale = _places(fact), _scale(fact)
        if scale is None or fact.clause_kind != "statement" or fact.negated or not {
                "subject", "comparison"} <= set(held):
            continue
        scale, way = _same_way(scale)
        pair = (_who(held["subject"]), _who(held["comparison"]))[::way]
        last[(scale, pair)] = i
    turned = {i for (scale, pair), i in last.items() if last.get((scale, pair[::-1]), -1) > i}
    gone = {repr(facts[i]) for i in turned}
    return tuple(f for f in facts if repr(f) not in gone)


def follows(question: ClauseThought, facts) -> tuple[ClauseThought, ...]:
    """What the order of the told things says to a question that compares."""
    held, scale = _places(question), _scale(question)
    if scale is None or question.clause_kind != "question" or "subject" not in held:
        return ()
    if "comparison" in held and _number(held["comparison"]) is not None:
        return _against_amount(question, facts)
    by_top = _told_top(question, scale, facts)
    if by_top and _top(question) is not None:
        return by_top
    found = _by_order(question, facts, scale, held)
    if _top(question) is None and by_top and not any(
            _who(_places(f)["subject"]) == _who(held["subject"])
            and _who(_places(f)["comparison"]) == _who(held["comparison"]) for f in found):
        found += by_top
    return found


def _by_order(question, facts, scale, held) -> tuple[ClauseThought, ...]:
    """What pairs and numbers told on one scale, and on those tied to it, say."""
    if (of := _top(question)) is not None and of != (None, None):
        return ()  # who of them is in the class, or a mountain, was not told
    orders = _orders(facts)
    scale, asked_way = _same_way(scale)
    pairs = {s: o.pairs() for s, o in orders.items()}
    names = {k: a for o in orders.values() for k, a in o.names.items()}
    pairs.setdefault(scale, {})
    known = {p: (r, False) for p, (r, strictly) in pairs[scale].items() if strictly}
    at_least = {p: r for p, (r, strictly) in pairs[scale].items() if not strictly}
    if (theirs := _number_scale(question, scale, orders)) is not None:
        for pair, (r, _) in pairs[theirs].items():
            known.setdefault(pair, (r, False))
    for other, way in _tied(scale, pairs).items():
        for (a, b), (r, strictly) in pairs[other].items():
            if not strictly:
                continue
            pair = (a, b) if way > 0 else (b, a)
            if pair not in known and pair[::-1] not in known:
                known[pair] = (r, True)
    if not known and not at_least:
        return ()
    known = {p[::asked_way]: told for p, told in known.items()}
    at_least = {p[::asked_way]: r for p, r in at_least.items()}
    standard = held.get("comparison")
    single = against_one(question)
    most = standard is not None and not single or any(
        m.lemma == _MOST for d in question.dependencies for m in d.argument.modifiers)
    if not single:
        everyone = {w for p in (*known, *at_least) for w in p}
        top = [w for w in everyone if all((w, o) in known for o in everyone - {w})]
        if len(top) != 1:
            return ()
        used = tuple(dict.fromkeys(f for (a, _), (r, _) in known.items() if a == top[0]
                                   for f in r))
        if _elsewhere(top[0], everyone, facts, scale):
            return ()
        # over everyone told of; that there is no one else is a guess
        guess = most or any(g for (a, _), (_, g) in known.items() if a == top[0])
        return (_made(question, names[top[0]], standard, False, used, guess),)
    result = []
    for (a, b), (records, guess) in known.items():
        result.append(_made(question, names[a], names[b], False, records, guess))
        result.append(_made(question, names[b], names[a], True, records, guess))
    result += [_made(question, names[b], names[a], True, r, False)
               for (a, b), r in at_least.items()]
    return tuple(result)


def _elsewhere(who, everyone, facts, scale) -> bool:
    """Whether he was compared in another way with one this order does not know («быстрее
    автобуса, но медленнее самолёта»): that may be the same thing said the other way round."""
    for fact in facts:
        held, other = _places(fact), _scale(fact)
        if other is None or _same_way(other)[0] == scale or not {
                "subject", "comparison"} <= set(held) or held["comparison"].head.lemma == _ALL:
            continue
        pair = {_who(held["subject"]), _who(held["comparison"])}
        if who in pair and pair - {who} - everyone:
            return True
    return False


def _number_scale(question, scale, orders):
    """The numbers «больше» speaks of: of the same doing («весит больше») or the same measure
    («скорость поезда больше скорости машины»)."""
    if scale[1] not in _WAY:
        return None
    named = ("measure", _places(question)["subject"].head.lemma) if (
        question.predicate_class == "copular") else ("number", question.predicate.lemma)
    found = [s for s in orders if s[:2] == named]
    return found[0] if len(found) == 1 else None


def _made(shape, who, whom, negated: bool, records, guess: bool) -> ClauseThought:
    from debilgi.language.semantic_graph import proposition_key

    def placed(d):
        if d.role == "subject":
            return replace(d, argument=replace(who, preposition=None,
                                               grammatical_case="nominative"))
        if d.role == "comparison" and whom is not None:
            return replace(d, argument=whom if whom.head.lemma == _ALL else replace(
                whom, preposition=None, grammatical_case="genitive"))
        if d.role in {"predicate_complement", "manner"}:  # how much more is not known
            return replace(d, argument=replace(d.argument, modifiers=tuple(
                m for m in d.argument.modifiers if m.lemma == _MOST)))
        return d

    dependencies = tuple(map(placed, shape.dependencies))
    if whom is not None and all(d.role != "comparison" for d in dependencies):
        dependencies += (SemanticDependency("comparison", replace(
            whom, preposition=None, grammatical_case="genitive"), head=_governed(shape)),)
    guess = guess or any("guess" in f.evidence for f in records)
    return replace(
        shape, clause_kind="statement", focus_role=None, negated=negated,
        dependencies=dependencies, response_polarity=None,
        evidence=(f"rule:{ORDERED}", *(("guess",) if guess else ()),
                  *(f"answer_on:{proposition_key(f)!r}" for f in records)),
        confidence=round(min(f.confidence for f in records) * (0.5 if guess else 0.9), 3))


def told_to(text: str, claims) -> tuple | None:
    """Those of ``claims`` that answer a question this module reads, or None when it is no such
    question. What only follows from them is for the search (``follows``)."""
    from debilgi.language.semantic_graph import _answered_by, read_thoughts
    from debilgi.language.together import read_together

    asked = read_ordered(text)
    if not asked and _MOST in lemmas_of(text):
        # «Кто самый высокий?»: «Оля выше Кати» alone is no answer to it
        most = read_thoughts(text, perspective="user")
        asked = most if all(_top(t) is not None for t in most) else ()
    if not asked:
        asked = read_together(text)
    if not asked or any(t.clause_kind != "question" for t in asked):
        return None
    people = {"я", "ты", "мы", "вы"}  # what is asked of the two in talk is not searched further
    if any(against_one(t) is not None and not any(
            d.argument.head.lemma in people for d in t.dependencies) for t in asked):
        return ()  # what was told on one scale is weighed together
    return tuple(c for c in claims if any(
        _answered_by(t, c.thought) is not None for t in asked))
