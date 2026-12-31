"""Russian morphology, case government and agreement checks backed by pymorphy3."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from itertools import pairwise
from os.path import commonprefix
from typing import Any, Protocol

from debilgi.events.models import Event, EventType
from debilgi.language import reading_budget
from debilgi.language.lexical_matching import false_friend_group, fuzzy_match_allowed
from debilgi.language.own_talk import by_voice
from debilgi.language.tokenizer import (
    elongation_variants,
    is_word_form,
    normalize_chat_token,
    normalize_word,
    tokenize,
)
from debilgi.storage.database import Database

try:
    import pymorphy3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - deployment fallback
    pymorphy3 = None

_MESSAGE_TYPES = {EventType.MESSAGE_CREATED, EventType.MESSAGE_REPLIED}
morphology_logger = logging.getLogger("debilgi.morphology_disambiguation")
spelling_logger = logging.getLogger("debilgi.spelling_correction")
_RUSSIAN_ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
_ASKED_IN_FULL = {"че": "что", "чё": "что", "каков": "какой", "какова": "какая",
                  "каково": "какое", "каковы": "какие"}
_NUMERIC_LITERAL_RE = re.compile(r"^[+-]?\d+(?:(?:\.\d+)+|,\d+)?(?:[%‰])?$")
_INFINITIVE_GOVERNOR_LEMMAS = frozenset(
    {
        "быть",
        "мочь",
        "хотеть",
        "должный",
        "намереваться",
        "пытаться",
        "начать",
        "стать",
        "продолжить",
        "перестать",
        "решить",
        "любить",
    }
)
CASE_NAMES = {
    "nomn": "nominative",
    "gent": "genitive",
    "gen1": "genitive",
    "gen2": "genitive",
    "datv": "dative",
    "accs": "accusative",
    "acc2": "accusative",
    "ablt": "instrumental",
    "loct": "prepositional",
    "loc1": "prepositional",
    "loc2": "prepositional",
    "voct": "vocative",
}
CASE_GRAMMEMES = {
    "nominative": "nomn",
    "genitive": "gent",
    "dative": "datv",
    "accusative": "accs",
    "instrumental": "ablt",
    "prepositional": "loct",
}
FEATURE_GRAMMEMES = {
    "short_participle": "PRTS",
    "short_adjective": "ADJS",
    "singular": "sing",
    "plural": "plur",
    "masculine": "masc",
    "feminine": "femn",
    "neuter": "neut",
    "past": "past",
    "present": "pres",
    "future": "futr",
    "first": "1per",
    "second": "2per",
    "third": "3per",
    "animate": "anim",
    "inanimate": "inan",
}
POS_NAMES = {
    "NOUN": "noun",
    "ADJF": "adjective",
    "ADJS": "adjective",
    "COMP": "adjective",
    "VERB": "verb",
    "INFN": "verb",
    "PRTF": "participle",
    "PRTS": "participle",
    "GRND": "gerund",
    "NUMR": "number",
    "ADVB": "adverb",
    "NPRO": "pronoun",
    "PRED": "predicate",
    "PREP": "preposition",
    "CONJ": "conjunction",
    "PRCL": "particle",
    "INTJ": "interjection",
}
PREPOSITION_CASES: dict[str, frozenset[str]] = {
    "без": frozenset({"genitive"}),
    "для": frozenset({"genitive"}),
    "до": frozenset({"genitive"}),
    "из": frozenset({"genitive"}),
    "от": frozenset({"genitive"}),
    "у": frozenset({"genitive"}),
    "около": frozenset({"genitive"}),
    "вокруг": frozenset({"genitive"}),
    "к": frozenset({"dative"}),
    "ко": frozenset({"dative"}),
    "по": frozenset({"dative", "prepositional", "accusative"}),
    "о": frozenset({"prepositional"}),
    "об": frozenset({"prepositional"}),
    "обо": frozenset({"prepositional"}),
    "при": frozenset({"prepositional"}),
    "над": frozenset({"instrumental"}),
    "перед": frozenset({"instrumental"}),
    "между": frozenset({"instrumental", "genitive"}),
    "под": frozenset({"instrumental", "accusative"}),
    "с": frozenset({"instrumental", "genitive"}),
    "со": frozenset({"instrumental", "genitive"}),
    "в": frozenset({"accusative", "prepositional"}),
    "во": frozenset({"accusative", "prepositional"}),
    "на": frozenset({"accusative", "prepositional"}),
    "за": frozenset({"accusative", "instrumental"}),
    "через": frozenset({"accusative"}),
    "про": frozenset({"accusative"}),
    **dict.fromkeys(("ввиду", "внутри", "после", "возле", "вместо", "против", "среди", "ради",
                     "кроме", "напротив", "вдоль", "мимо", "из-за", "из-под"),
                    frozenset({"genitive"})),
}


# words everybody knows, one for each common way a thing changes: a new word goes as one of them
_UNCHANGING_LIKE = "кенгуру"
_DECLINED_LIKE = ("волк", "знак", "слон", "стол", "врач", "нож",
                  "собака", "книга", "корова", "монета", "груша")
_VOWELS = "аеёиоуыэюяьъй"
_OWN_LETTERS = re.compile(r"[а-яё-]+", re.I)


def _class(letter: str) -> str:
    """The letters before an end that take the same ends («волки», «собаки», but «слоны»)."""
    return next((kind for kind in ("гкх", "жшчщ") if letter in kind), "")


_HARDLY_SO, _MOSTLY_SO = 0.35, 0.6


def _used_as(text, tokens, alternatives):
    """(``DEBILGI_THOUGHT_HEARD``) What the book of real talk puts right: a word taken for a thing
    that beside these neighbours is mostly a doing or a quality told of someone («Петя прав» is
    not «of rights», «снег выпал» is no thing). Which form of one kind it is, the clause tells."""
    from debilgi.config import thought_heard_enabled

    if not thought_heard_enabled() or not any(
            len({r.part_of_speech for r in o}) > 1 for o in alternatives):
        return lambda index, chosen, scored: None
    from debilgi.language.heard_forms import form_key, heard, kind_of

    book = heard()
    if book is None or book.chain is None:
        return lambda index, chosen, scored: None
    said, shares = book.weigh(text)
    at, place = 0, {}
    for i, token in enumerate(tokens):
        found = next((k for k in range(at, min(at + 4, len(said)))
                      if said[k] == form_key(token)), None)
        if found is not None and shares:
            place[i], at = shares[found], found + 1

    def put_right(index: int, chosen, scored):
        kinds = place.get(index)
        if kinds is None or not chosen.is_known or kind_of(chosen)[0] != "N":
            return None
        sorts: dict[str, float] = {}
        for kind, share in kinds.items():
            sorts[kind[0]] = sorts.get(kind[0], 0.0) + share
        likeliest = max(sorts, key=sorts.get)
        if sorts.get("N", 0.0) > _HARDLY_SO or sorts[likeliest] < _MOSTLY_SO or (
                likeliest not in {"V", "S"}):
            return None
        return max(((score, r) for score, r in scored if r.is_known
                    and kind_of(r)[0] == likeliest), key=lambda item: item[0], default=None)

    return put_right


def _same_end(like: str, word: str) -> str | None:
    """What stands in ``like`` before the end it shares with ``word`` («корм» of «кормил», for
    «заскамил»: the shared «м» stays with what comes before the change)."""
    k = 0
    while k < min(len(like), len(word)) - 1 and like[-k - 1] == word[-k - 1]:
        k += 1
    return like[:-k] if k else None


def _likelier_doing(readings: tuple[MorphologicalReading, ...]):
    """(``DEBILGI_THOUGHT_HEARD``) «спорю» is of «спорить» and of «спороть»: the doing people do
    talk of comes first."""
    from debilgi.config import thought_heard_enabled

    if len(readings) < 2 or readings[0].part_of_speech != "verb" or not readings[0].is_known or (
            not thought_heard_enabled()):
        return readings
    from debilgi.language.heard_forms import form_key, heard

    book = heard()
    if book is None or form_key(readings[0].lemma) in book.common:
        return readings
    better = [r for r in readings if r.part_of_speech == "verb" and r.is_known
              and form_key(r.lemma) in book.common]
    return (*better, *(r for r in readings if r not in better))


def _keep_unknown_word_lemma(
    surface: str, readings: list[MorphologicalReading]
) -> list[MorphologicalReading]:
    """A word the dictionary does not know keeps its own spelling as a lemma (4.35, flag only).

    pymorphy's predictor lemmatizes an unknown word by suffix paradigms, and sometimes rewrites
    the stem to do it (``долбоёб`` -> verb ``долбоести``; the realizer then says ``долбоёл``).
    A guessed reading is a stem rewrite when the word does not begin with the lemma's stem (the
    lemma minus its citation ending): ``долбоёб`` is not ``долбоес-`` + ending, it only fits the
    closed irregular class of ``-ести`` verbs. When another reading keeps the word itself as the
    lemma, the rewrite is dropped, so an unknown word is never replaced by someone else's lemma.
    """
    from debilgi.config import thought_content_enabled

    if (len(readings) < 2 or any(item.is_known for item in readings)
            or not thought_content_enabled()):
        return readings

    plain = surface.replace("ё", "е")

    def rewritten(item: MorphologicalReading) -> bool:
        lemma = (item.lemma or "").replace("ё", "е")
        if lemma == plain:
            return False
        stem = lemma[:-2] if lemma.endswith("ся") else lemma
        for _ in range(2):
            if stem and stem[-1] in "аяоеиыуюэьйтч":
                stem = stem[:-1]
        return not plain.startswith(stem)

    if any(item.lemma == surface for item in readings):
        readings = [item for item in readings if not rewritten(item)] or readings
    return _guessed_no_further(surface, readings)


def _guessed_no_further(surface: str, readings: list[MorphologicalReading]):
    """What the predictor guesses of a word nobody told it about, without what it makes up: no «ё»
    that was not written («шейдер», not «шейдёр»); not the few old plurals on «-а» where the same
    word fits as one («воркера» is one worker, «доктора» are many); and whether the thing is alive
    is open, so its plural may be done to as well as do («пишет логи»)."""
    if "ё" not in surface:
        readings = [r for r in readings if "ё" not in (r.lemma or "")] or readings
    one = {r.lemma for r in readings if r.number == "singular" and r.case == "genitive"}
    readings = [r for r in readings if not (
        r.number == "plural" and r.gender == "masculine" and surface.endswith(("а", "я"))
        and r.lemma in one)]
    told = {(r.lemma, r.case, r.number) for r in readings}
    return readings + [
        replace(r, case="accusative", animacy="inanimate", score=r.score / 2,
                grammemes=r.grammemes - {"nomn", "anim"} | {"accs", "inan"})
        for r in readings if r.part_of_speech == "noun" and r.number == "plural"
        and r.case == "nominative" and (r.lemma, "accusative", "plural") not in told]


@dataclass(frozen=True, slots=True)
class MorphologicalReading:
    surface_form: str
    lemma: str
    part_of_speech: str | None
    case: str | None
    number: str | None
    gender: str | None
    tense: str | None
    person: str | None
    animacy: str | None
    aspect: str | None
    mood: str | None
    voice: str | None
    transitivity: str | None
    score: float
    grammemes: frozenset[str]
    corrected_form: str | None = None
    is_known: bool = False

    def features(self) -> dict[str, str]:
        values = {
            "case": self.case,
            "number": self.number,
            "gender": self.gender,
            "tense": self.tense,
            "person": self.person,
            "animacy": self.animacy,
            "aspect": self.aspect,
            "mood": self.mood,
            "voice": self.voice,
            "transitivity": self.transitivity,
        }
        return {name: value for name, value in values.items() if value is not None}

    @property
    def analysis_kind(self) -> str:
        if "LITR" in self.grammemes:
            return "numeric_literal"
        if self.corrected_form is not None:
            return "corrected"
        return "dictionary" if self.is_known else "guessed"


@dataclass(frozen=True, slots=True)
class GrammarIssue:
    kind: str
    token_index: int
    message: str
    expected: tuple[str, ...] = ()
    actual: str | None = None


@dataclass(frozen=True, slots=True)
class SentenceAnalysis:
    text: str
    tokens: tuple[str, ...]
    readings: tuple[MorphologicalReading | None, ...]
    alternatives: tuple[tuple[MorphologicalReading, ...], ...]
    issues: tuple[GrammarIssue, ...]
    agreement_score: float
    confidence: float

    @property
    def lemmas(self) -> tuple[str, ...]:
        return tuple(
            reading.lemma if reading is not None else token.casefold()
            for token, reading in zip(self.tokens, self.readings, strict=True)
            if token[:1].isalnum()
        )

    @property
    def cases(self) -> tuple[str, ...]:
        return tuple(reading.case for reading in self.readings if reading and reading.case)


def _once_a_line(work):
    """What is asked of a whole line is worked out once for it, not for each reading of a word."""
    held = ((), None)

    @wraps(work)
    def told(*line):
        nonlocal held
        of, made = held
        if len(of) != len(line) or any(a is not b for a, b in zip(of, line, strict=True)):
            made = work(*line)
            held = line, made
        return made

    return told


@_once_a_line
def _existential_holder_index(
    tokens: tuple[str, ...],
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> int | None:
    """Find the holder in Russian ``у X есть Y`` without choosing a word sense."""

    for index, token in enumerate(tokens[:-1]):
        if normalize_word(token) != "у":
            continue
        for following in range(index + 1, min(len(tokens), index + 3)):
            if any(
                item.part_of_speech in {"noun", "pronoun"} and item.case == "genitive"
                for item in alternatives[following]
            ):
                return following
    return None


@_once_a_line
def _existential_predicate_index(
    tokens: tuple[str, ...],
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> int | None:
    if _existential_holder_index(tokens, alternatives) is None:
        return None
    return next(
        (
            index
            for index, token in enumerate(tokens)
            if normalize_word(token) in {"есть", "нет", "имеется", "имеются"}
        ),
        None,
    )


@lru_cache(maxsize=1)
def dictionary():
    """The dictionary of forms, one for all who look into it: a copy is 20 MB."""
    return pymorphy3.MorphAnalyzer() if pymorphy3 is not None else None


class RussianMorphology:
    def __init__(self) -> None:
        self._analyzer = dictionary()
        self._spelling_correction = lru_cache(maxsize=32768)(self._spelling_correction)

    def knows(self, word: str) -> bool:
        """Is this very form in the dictionary (no correction of its spelling)?"""
        return self._analyzer is not None and self._analyzer.word_is_known(normalize_word(word))

    def parse_word(self, word: str) -> tuple[MorphologicalReading, ...]:
        """What a word may be: worked out once for a message, however many times it is read."""
        from debilgi.language.own_talk import as_heard_now

        if (told := reading_budget.words()) is None:
            return self._told_of_word(word)
        key = id(self), word, as_heard_now()
        if key not in told:
            told[key] = self._told_of_word(word)
        return told[key]

    def _told_of_word(self, word: str) -> tuple[MorphologicalReading, ...]:
        from debilgi.language.own_talk import UNCHANGING, is_told, lemma_told, taken_for

        said = normalize_word(word)
        if (taken := taken_for(said)) and taken[0] == UNCHANGING:
            return self._unchanging(said, name=taken[1:2].isupper())
        # what the book of talk says is not cached with the dictionary: it may be read anew
        readings = self._parse_word(word)
        if readings and readings[0].corrected_form and not self._is_used(readings[0]):
            readings = self._parse_word(word, corrected=False)
        if readings and (taken or not readings[0].is_known) and not readings[0].corrected_form:
            if taken or is_told(said):
                lemma = taken.casefold() if taken else lemma_told(said)
                readings = tuple(r for r in self._guessed(said) if lemma in {None, r.lemma})
                if taken and taken[0].isupper():
                    readings = tuple(
                        replace(r, grammemes=r.grammemes | {"Name"}) for r in readings
                        if r.animacy == "animate" and r.number == "singular") or readings
                if not readings:  # («зелибо»: the end of no form of anything)
                    return self._unchanging(said) if said[-1] in _VOWELS else self._parse_word(
                        word)
                sure = sum(r.score for r in readings) or 1.0
                return tuple(replace(r, is_known=True, score=r.score / sure) for r in readings)
        return self._by_its_tail(said, _likelier_doing(readings))

    def _by_its_tail(self, word: str, readings: tuple[MorphologicalReading, ...]):
        """(``DEBILGI_THOUGHT_HEARD``) A word no dictionary has is first what words ending so
        mostly are: «уебанскую» says what kind, «заскамил» tells of a doing, and goes as «кормил»
        does. Whether it is done to anything nobody has told yet."""
        from debilgi.config import thought_heard_enabled
        from debilgi.language.by_tail import LIKELY, doing_share, goes_as

        if not readings or any(r.is_known or r.corrected_form for r in readings) or (
                not thought_heard_enabled() or (share := doing_share(word)) is None):
            return readings
        doing = tuple(replace(r, transitivity=None, grammemes=r.grammemes - {"tran", "intr"})
                      for r in readings if r.part_of_speech == "verb")
        other = tuple(replace(r, score=r.score * (1 - share)) for r in readings
                      if r.part_of_speech != "verb")
        if share < LIKELY:
            doing = tuple(replace(r, score=r.score * share) for r in doing)
            return (*doing, *other) if share > 1 - LIKELY and (
                readings[0].part_of_speech == "verb") else (*other, *doing)
        if not doing and (like := goes_as(word)):
            doing = tuple(
                replace(r, surface_form=word, lemma=own + r.lemma[len(root):], is_known=False,
                        score=.38, transitivity=None, grammemes=r.grammemes - {"tran", "intr"})
                for r in self._parse_word(like, corrected=False)
                if r.part_of_speech == "verb" and (root := _same_end(like, word)) is not None
                and r.lemma.startswith(root) and (own := word[:len(word) - len(like) + len(root)]))
        return (*doing, *other)

    def guessed(self, word: str) -> tuple[MorphologicalReading, ...]:
        """All that the end of a word no dictionary has may say."""
        return self._parse_word(normalize_word(word), corrected=False)

    def _unchanging(self, word: str, name: bool = False) -> tuple[MorphologicalReading, ...]:
        """A new word that has one form, as «кенгуру» has."""
        return tuple(replace(r, surface_form=word, lemma=word, grammemes=(
            r.grammemes | {"Name"} if name else r.grammemes))
            for r in self._parse_word(_UNCHANGING_LIKE) if r.number == "singular" or not name)

    def guessed_lemmas(self, word: str, form: tuple[str, str] | None = None) -> tuple[str, ...]:
        """What a word no dictionary has may be a form of; of this case and number, if given."""
        return tuple(r.lemma for r in self._guessed(word) if form in {None, (r.case, r.number)})

    @by_voice(4096)
    def _guessed(self, word: str) -> tuple[MorphologicalReading, ...]:
        """A word no dictionary has as a thing: by what the guesser says of its end, and by how
        words everybody knows change («балпыху» goes as «рыбу» does, or as «столу»)."""
        # (whose name it may be, the guesser tells by the end alone: «шмарник» is no surname yet)
        if not _OWN_LETTERS.fullmatch(word):
            return ()
        # (one that ends as «собака» does is a «she», until something tells otherwise)
        found = {(r.lemma, r.case, r.number, r.animacy): replace(
            r, grammemes=r.grammemes - {"Name", "Surn", "Patr", "Geox", "Orgn"})
                 for r in sorted(self._parse_word(word, corrected=False), key=lambda r: (
                     r.gender == "feminine")) if r.part_of_speech == "noun" and (
                         r.gender != "neuter" or r.lemma[-1:] not in {"а", "я"})}
        for like in _DECLINED_LIKE:
            stem = like[:-1] if like[-1] == "а" else like
            for form in self._analyzer.parse(like)[0].lexeme:
                end = form.word[len(stem):]
                own = word[:len(word) - len(end)]
                if not form.word.startswith(stem) or not word.endswith(end) or len(own) < 3 or (
                        own[-1] in _VOWELS or _class(own[-1]) != _class(stem[-1])):
                    continue
                for r in self._parse_word(form.word):
                    if r.part_of_speech == "noun" and r.lemma == like:
                        lemma = own + like[len(stem):]
                        found.setdefault((lemma, r.case, r.number, r.animacy), replace(
                            r, surface_form=word, lemma=lemma, is_known=False, score=0.1))
        return tuple(found.values())

    def slip_of(self, word: str) -> str | None:
        """The word people use that this one, in no dictionary, is one keystroke away from."""
        if self._analyzer is None or self.knows(word):
            return None
        meant = self._spelling_correction(normalize_word(word))
        readings = self.parse_word(word) if meant else ()
        return meant if readings and readings[0].corrected_form == meant else None

    def _is_said(self, form: str) -> bool:
        from debilgi.language.heard_forms import form_key, heard

        return (book := heard()) is not None and any(
            form_key(one) in book.common for one in (
                form, *(str(item.normal_form) for item in self._analyzer.parse(form)[:1])))

    def _is_used(self, reading: MorphologicalReading) -> bool:
        """A word no dictionary has is a slip for a known one only when people use that one:
        «кортошка» is «картошка», and «воркер» is a word of its own, since nobody talks of any
        «волкер»."""
        from debilgi.config import thought_heard_enabled
        from debilgi.language.heard_forms import form_key, heard

        if not thought_heard_enabled():
            return True
        book = heard()
        if book is None:  # nothing is known of what people say; a surname is no slip even so
            return not all("Surn" in item.tag
                           for item in self._analyzer.parse(reading.corrected_form))
        # (two letters of a word that changed places make no new word, used or not, «катаолг»;
        # unless people say this one too: «пикча» is no «пичка»)
        said = form_key(reading.surface_form)
        return form_key(reading.corrected_form) in book.common or (
            sorted(form_key(reading.corrected_form)) == sorted(said)
            and len(said) >= _LONG_ENOUGH and said not in book.chain.worn)

    @by_voice(50_000)
    def _parse_word(self, word: str, corrected: bool = True) -> tuple[MorphologicalReading, ...]:
        normalized = normalize_word(word)
        if not normalized or self._analyzer is None:
            return ()
        if normalized in {"ок", "окей"}:
            return (MorphologicalReading(normalized, normalized, "interjection",
                    None, None, None, None, None, None, None, None, None, None,
                    1.0, frozenset({"INTJ"}), is_known=True),)
        if _NUMERIC_LITERAL_RE.fullmatch(normalized):
            return (_numeric_reading(normalized),)
        if not is_word_form(normalized):
            return ()
        if _foreign_enabled() and _FOREIGN_RE.fullmatch(normalized):
            return _foreign_readings(normalized)
        chat_form = normalize_chat_token(
            normalized,
            is_known=self._analyzer.word_is_known,
        )
        # Colloquial interrogatives retain their surface, but share the
        # grammatical reading of the full form throughout the meaning IR.
        # («Какова масса?» is «Какая масса?»: the dictionary has it as a form of «каковой», which
        # nobody asks by)
        analysis_form = _ASKED_IN_FULL.get(chat_form.canonical, chat_form.canonical)
        parsed = self._analyzer.parse(analysis_form)
        corrected_form: str | None = analysis_form if analysis_form != normalized else None
        if corrected_form is not None:
            spelling_logger.info(
                "word=%r corrected=%r reason=expressive_%s intensity=%.3f",
                normalized,
                corrected_form,
                chat_form.kind,
                chat_form.intensity,
            )
        if (
            parsed
            and not any(item.is_known for item in parsed)
            and not self._productive_ka_form_is_plausible(
                analysis_form,
                parsed,
            )
        ):
            spelling_correction = self._spelling_correction(analysis_form) if corrected else None
            if spelling_correction is not None:
                corrected_form = spelling_correction
                parsed = self._analyzer.parse(spelling_correction)
                spelling_logger.info(
                    "word=%r corrected=%r reason=unique_known_single_edit",
                    normalized,
                    spelling_correction,
                )
        readings: list[MorphologicalReading] = []
        seen: set[tuple[str, frozenset[str]]] = set()
        for item in parsed:
            key = (
                str(item.normal_form),
                frozenset(str(grammeme) for grammeme in item.tag.grammemes),
            )
            if key in seen:
                continue
            seen.add(key)
            readings.append(_reading(normalized, item, corrected_form=corrected_form))
        readings = _keep_unknown_word_lemma(normalized, readings)
        if chat_form.kind == "elongation":
            for variant in elongation_variants(normalized):
                if variant == analysis_form or not self._analyzer.word_is_known(variant):
                    continue
                for item in self._analyzer.parse(variant):
                    key = (str(item.normal_form), frozenset(map(str, item.tag.grammemes)))
                    if key not in seen:
                        seen.add(key)
                        readings.append(_reading(normalized, item, corrected_form=variant))
        whole = tuple(r for r in readings if not {"ADJF", "Abbr"} <= r.grammemes)
        if len(whole) < len(readings) and max((r.score for r in whole), default=0) > max(
                r.score for r in readings if r not in whole):
            from debilgi.config import thought_parts_enabled

            if thought_parts_enabled():
                return whole  # «кит» is the animal; cut short it would be «кит.»
        return tuple(readings)

    def best(self, word: str) -> MorphologicalReading | None:
        readings = self.parse_word(word)
        if not readings:
            return None
        normalized = normalize_word(word)
        if normalized.endswith("ку"):
            productive_lemma = f"{normalized[:-1]}а"
            productive = tuple(
                reading
                for reading in readings
                if reading.lemma == productive_lemma
                and reading.part_of_speech == "noun"
                and reading.case == "accusative"
                and reading.gender == "feminine"
            )
            if productive:
                return max(productive, key=lambda reading: reading.score)
        if normalized.endswith("ка"):
            feminine_lemma = tuple(
                reading
                for reading in readings
                if reading.lemma == normalized
                and reading.part_of_speech == "noun"
                and reading.gender == "feminine"
                and "Fixd" not in reading.grammemes
            )
            if feminine_lemma:
                return max(feminine_lemma, key=lambda reading: reading.score)
        exact_lemma = tuple(reading for reading in readings if reading.lemma == normalized)
        if exact_lemma and false_friend_group(normalized) is not None:
            return max(exact_lemma, key=lambda reading: reading.score)
        return readings[0]

    def reading_in_context(
        self,
        word: str,
        context: str | None,
    ) -> MorphologicalReading | None:
        normalized = normalize_word(word)
        if context:
            sentence = self.analyze_sentence(context)
            for token, reading in zip(sentence.tokens, sentence.readings, strict=True):
                if normalize_word(token) == normalized and reading is not None:
                    return reading
        return self.best(normalized)

    @by_voice(512)
    def analyze_sentence(self, text: str, whole: bool | None = None) -> SentenceAnalysis:
        """``whole``: the readings of a clause are weighed together; ``None``: as the flag says."""
        if whole is None:
            from debilgi.config import thought_whole_line_enabled

            whole = thought_whole_line_enabled()
        tokens = tokenize(text)
        alternatives = tuple(self.parse_word(token) for token in tokens)
        if whole:
            alternatives = self._names_as_written(text, tokens, alternatives)
        readings = self._contextual_readings(text, tokens, alternatives, whole)
        issues = (
            *self._preposition_issues(tokens, readings),
            *self._agreement_issues(tokens, readings),
        )
        meaningful = tuple(reading for reading in readings if reading is not None)
        morphology_confidence = (
            sum(reading.score for reading in meaningful) / len(meaningful) if meaningful else 0.0
        )
        agreement = max(0.0, 1.0 - len(issues) / max(1, len(meaningful)))
        return SentenceAnalysis(
            text=text,
            tokens=tokens,
            readings=readings,
            alternatives=alternatives,
            issues=tuple(issues),
            agreement_score=agreement,
            confidence=min(1.0, morphology_confidence * 0.65 + agreement * 0.35),
        )

    def _by_her_own_name(self, reading):
        """A woman's surname is a word of its own: «Петрова» is not «Петров» in another form."""
        if (reading is None or "Surn" not in reading.grammemes or reading.gender != "feminine"
                or reading.number != "singular"):
            return reading
        for item in self._analyzer.parse(reading.corrected_form or reading.surface_form):
            if "Surn" in item.tag and "femn" in item.tag and item.normal_form == reading.lemma:
                named = item.inflect({"nomn", "sing", "femn"})
                return replace(reading, lemma=str(named.word)) if named else reading
        return reading

    def _names_as_written(self, text, tokens, alternatives):
        """A word with a capital may be a name no dictionary holds: beside the known word it was
        corrected to it keeps the readings of its own form («Бумын» is not a slip for «бумы»)."""
        result = list(alternatives)
        for i in _capitals(text, tokens):
            options, word = alternatives[i], normalize_word(tokens[i])
            if options and self._analyzer is not None and all(r.corrected_form for r in options):
                own = [_reading(word, item) for item in self._analyzer.parse(word)]
                result[i] = (*_keep_unknown_word_lemma(word, own), *options)
            asked = self.expected_cases(tokens[i - 1]) if i else frozenset()
            if asked and options and all(
                    r.part_of_speech == "noun" and r.case == "nominative" and r.number != "plural"
                    for r in result[i]) and word[-1:] not in set("аеёийоуыэюя"):
                # «у Аружан»: a woman's name on a consonant keeps one form in every case
                result[i] = tuple(replace(r, case=case, grammemes=r.grammemes | {"Fixd"})
                                  for r in result[i] for case in sorted(asked))
        for i in _double_names(text, tokens):
            # «Прокудин-Горский»: two capitals in one word are a name of somebody, though its end
            # is that of «горский»; before a thing it agrees with it only says what kind
            after = alternatives[i + 1] if i + 1 < len(alternatives) else ()
            if (options := result[i]) and not any(r.is_known and r.part_of_speech == "noun"
                                                  for r in options) and (named := tuple(
                    replace(r, part_of_speech="noun", animacy="animate", is_known=True,
                            grammemes=r.grammemes | {"Surn", "Name"})
                    for r in options if r.part_of_speech in {"adjective", "noun"} and r.case
                    and not (r.case == "accusative" and r.gender == "masculine" and any(
                        n.case == "nominative" and n.surface_form == r.surface_form
                        for n in options))  # (somebody met is «Горского»)
                    and r.number == "singular" and not any(
                        n.part_of_speech == "noun" and n.is_known and not _feature_mismatches(
                            r, n, ("case", "number", "gender")) for n in after))):
                result[i] = named
        for i, options in enumerate(alternatives[:-1]):
            # «белые медведи», «красные рыбки»: before the thing it agrees with, a word that is
            # also said for a thing by itself («больной», «некоторые») only says what that thing
            # is like, or which of them
            says = [r for r in options if r.part_of_speech == "adjective" and r.case and r.is_known]
            if not says or not any(r.part_of_speech == "noun" or r.part_of_speech == "pronoun"
                                   and r.number == "plural" for r in options):
                continue
            of = i + 1
            while of < len(alternatives) - 1 and alternatives[of] and all(
                    r.part_of_speech == "adjective" for r in alternatives[of]):
                of += 1
            if not any(r.part_of_speech == "adverb" for r in alternatives[of]) and (agrees := tuple(
                    r for r in says if any(
                        n.part_of_speech == "noun" and n.is_known and not _feature_mismatches(
                            r, n, ("case", "number", "gender")) for n in alternatives[of]))):
                result[i] = agrees
        for i, (options, after) in enumerate(pairwise(alternatives)):
            if options and not any(r.is_known for r in options) and (likely := tuple(
                    r for r in options if r.part_of_speech == "adjective" and r.case and any(
                        n.part_of_speech == "noun" and not _feature_mismatches(
                            r, n, ("case", "number", "gender")) for n in after))):
                # «глокая куздра»: what nobody knows, in one form with the thing after it, says
                # what that thing is like
                result[i] = likely
        return tuple(result)

    def _contextual_readings(
        self,
        text: str,
        tokens: tuple[str, ...],
        alternatives: tuple[tuple[MorphologicalReading, ...], ...],
        whole: bool,
    ) -> tuple[MorphologicalReading | None, ...]:
        selected: list[MorphologicalReading | None] = []
        used = _used_as(text, tokens, alternatives)
        for index, options in enumerate(alternatives):
            reading_budget.check()
            if not options:
                selected.append(None)
                continue
            scored = tuple(
                (
                    self._contextual_score(index, candidate, tokens, alternatives),
                    candidate,
                )
                for candidate in options
            )
            score, chosen = max(scored, key=lambda item: item[0])
            score, chosen = used(index, chosen, scored) or (score, chosen)
            selected.append(chosen)
            if len(options) > 1:
                morphology_logger.info(
                    "word=%r alternatives=%s selected=%s reason=%s context=%r",
                    tokens[index],
                    tuple(_reading_log_value(item) for item in options),
                    _reading_log_value(chosen),
                    _selection_reason(index, chosen, tokens, alternatives, score),
                    " ".join(text.split())[:400],
                )
        if whole:
            from debilgi.language.whole_line import NAMES, read_together

            capitals = _capitals(text, tokens)

            def likely(index, reading) -> float:
                # a name written with no capital is less likely than a word («видел котов?»)
                score = reading.score
                if index not in capitals and NAMES & reading.grammemes:
                    score -= 0.8
                if not reading.is_known:
                    # a word met for the first time is taken as it is written («фепы»: «феп», not
                    # «фёпа»), so it is one word in every line
                    score += 0.02 * len(commonprefix((reading.lemma, reading.surface_form)))
                return score

            together = read_together(
                tokens, alternatives, selected, likely,
                lambda index: _asked_by_preposition(self, index, tokens, alternatives))
            return tuple(self._by_her_own_name(r) for r in together)
        return tuple(selected)

    def _contextual_score(
        self,
        index: int,
        candidate: MorphologicalReading,
        tokens: tuple[str, ...],
        alternatives: tuple[tuple[MorphologicalReading, ...], ...],
    ) -> float:
        score = candidate.score
        surface = normalize_word(tokens[index])
        if (surface == "чем" and index == 0
                and candidate.lemma == "что" and candidate.case == "instrumental"
                and "тем" not in {normalize_word(t) for t in tokens}
                and any(r.part_of_speech == "verb" and "INFN" not in r.grammemes
                        for options in alternatives[index + 1:] for r in options)):
            # At a clause opening before a finite predicate, this is the
            # instrumental interrogative, rather than comparative conjunction.
            score += 1.40
        if (candidate.part_of_speech == "noun" and candidate.case == "nominative"
                and not any(r.part_of_speech in {"preposition", "conjunction", "particle"}
                            for r in alternatives[index])
                and _object_asked_before(index, tokens, alternatives)
                and any(r.lemma == candidate.lemma and r.case == "accusative"
                        for r in alternatives[index])):
            # (``DEBILGI_THOUGHT_READING``) «Что любит дочь Тани?», «Кого любит дочь?»: the
            # question word already stands for the object, so a noun that may be either is the
            # subject
            score += 1.10
        likely_finite_predicate = _has_likely_finite_predicate(alternatives)
        infinitive_governor = _infinitive_governor(index, alternatives)
        has_infinitive_alternative = any(
            reading.part_of_speech == "verb" and "INFN" in reading.grammemes
            for reading in alternatives[index]
        )
        if "INFN" in candidate.grammemes and infinitive_governor is not None:
            score += 1.45
        elif (
            candidate.part_of_speech == "noun"
            and has_infinitive_alternative
            and infinitive_governor is not None
        ):
            score -= 0.72
        if surface == "ли":
            if candidate.part_of_speech == "particle":
                score += 2.20
            elif candidate.part_of_speech == "conjunction":
                score += 0.55
            else:
                score -= 1.80
        elif surface in {"и", "а", "но", "зато", "либо"}:
            score += 1.10 if candidate.part_of_speech == "conjunction" else -0.55
        elif surface in {"не", "ни", "же", "бы", "ведь"}:
            score += 1.10 if candidate.part_of_speech == "particle" else -0.55
        if surface == "это":
            next_lexical_index = next(
                (
                    following
                    for following in range(index + 1, len(tokens))
                    if tokens[following][:1].isalnum()
                ),
                None,
            )
            next_has_noun = bool(
                next_lexical_index is not None
                and any(
                    reading.part_of_speech == "noun" for reading in alternatives[next_lexical_index]
                )
            )
            if next_has_noun:
                # Demonstrative determiner: ``это имя``, ``это мнение``.
                if candidate.part_of_speech == "adjective" and candidate.lemma == "этот":
                    score += 1.65
                elif candidate.part_of_speech == "particle":
                    score -= 0.55
            else:
                has_later_finite_predicate = any(
                    reading.part_of_speech in {"verb", "predicate"}
                    and "INFN" not in reading.grammemes
                    for options in alternatives[index + 1 :]
                    for reading in options
                )
                if candidate.part_of_speech == "pronoun" and candidate.case == "nominative":
                    score += 1.40 if has_later_finite_predicate else 0.72
                elif candidate.part_of_speech == "particle" and has_later_finite_predicate:
                    score -= 0.48
        existential_predicate = _existential_predicate_index(tokens, alternatives)
        existential_holder = _existential_holder_index(tokens, alternatives)
        if surface == "есть" and existential_holder is not None:
            if candidate.lemma == "быть" and "VERB" in candidate.grammemes:
                score += 2.40
            elif "INFN" in candidate.grammemes:
                score -= 0.90
        if (
            existential_predicate is not None
            and index > existential_predicate
            and candidate.part_of_speech == "noun"
            and surface not in {"ли", "же", "бы", "ведь"}
            and not _governs_next(index, alternatives)
        ):
            score += 0.82 if candidate.case == "nominative" else -0.28
        if candidate.lemma == surface:
            score += 0.30
        expected = _governing_preposition_cases(self, index, tokens, alternatives)
        if normalize_chat_token(surface).kind == "elongation" and not expected:
            # A free expressive reaction favours the particle reading. A
            # preposition instead supplies case evidence for the pronoun.
            if candidate.part_of_speech in {"particle", "interjection"}:
                score += 1.25
            elif candidate.part_of_speech == "pronoun" and candidate.case != "nominative":
                score -= 0.70
        if expected:
            if candidate.part_of_speech in {"noun", "pronoun", "adjective", "participle"}:
                score += 1.20 if candidate.case in expected else -0.40
            else:
                score -= 0.45
        previous_options = alternatives[index - 1] if index > 0 else ()
        next_options = alternatives[index + 1] if index + 1 < len(alternatives) else ()
        follows_transitive_verb = any(
            item.part_of_speech == "verb" and "tran" in item.grammemes for item in previous_options
        )
        next_has_noun = any(item.part_of_speech == "noun" for item in next_options)
        previous_transitive = _nearest_verb(
            alternatives,
            index,
            direction=-1,
            maximum_distance=3,
            require_transitive=True,
        )
        following_transitive = _nearest_verb(
            alternatives,
            index,
            direction=1,
            maximum_distance=3,
            require_transitive=True,
        )
        if candidate.part_of_speech in {"noun", "pronoun"}:
            definitional_subject = (
                index >= 2
                and normalize_word(tokens[index - 2]) == "что"
                and normalize_word(tokens[index - 1]) in {"такой", "такая", "такое", "такие"}
            )
            if definitional_subject:
                score += 1.10 if candidate.case == "nominative" else -0.32
            if previous_transitive is not None:
                verb_index, verb = previous_transitive
                imperative = "impr" in verb.grammemes
                if candidate.case == "accusative":
                    score += 0.78 if imperative else 0.54
                elif candidate.case == "nominative" and imperative:
                    score -= 0.34
            if following_transitive is not None:
                verb_index, verb = following_transitive
                has_other_subject = _has_nominative_argument(
                    alternatives,
                    excluded_index=index,
                    # Only an overt nominative between a preposed nominal and
                    # its verb licenses the object reading (``небо ты
                    # любишь``). Looking past the verb made an unrelated
                    # object candidate corrupt the subject itself: ``лиса
                    # нашла ключ`` was selected as masculine ``лис`` in the
                    # accusative merely because ``ключ`` also has a
                    # nominative dictionary reading.
                    start=index + 1,
                    end=verb_index,
                )
                implicit_person = verb.person in {"first", "second"} or "impr" in verb.grammemes
                if has_other_subject or implicit_person:
                    if candidate.case == "accusative":
                        score += 0.82
                    elif candidate.case == "nominative":
                        score -= 0.26
            if index > 0 and normalize_word(tokens[index - 1]) == "это":
                preceding_finite = _nearest_verb(
                    alternatives,
                    index,
                    direction=-1,
                    maximum_distance=3,
                    require_transitive=False,
                )
                if preceding_finite is None or "intr" in preceding_finite[1].grammemes:
                    score += 0.64 if candidate.case == "nominative" else -0.18
            if not likely_finite_predicate and not expected:
                score += 0.32 if candidate.case == "nominative" else -0.08
        if (
            candidate.part_of_speech == "pronoun"
            and candidate.case == "accusative"
            and follows_transitive_verb
        ):
            score += 0.58
        if (
            candidate.part_of_speech == "adjective"
            and "Apro" in candidate.grammemes
            and not next_has_noun
        ):
            score -= 0.52
        if candidate.part_of_speech == "verb":
            agreement = _subject_agreement_features(index, tokens, alternatives)
            if "INFN" not in candidate.grammemes and agreement:
                score += _predicate_agreement_score(candidate, agreement)
            if any(
                item.part_of_speech == "pronoun" and item.case == "nominative"
                for item in previous_options
            ):
                score += 0.35
            if any(
                item.part_of_speech == "noun" and item.case == "accusative" for item in next_options
            ):
                score += 0.25
        if candidate.part_of_speech == "noun":
            for adjective in previous_options:
                if adjective.part_of_speech != "adjective":
                    continue
                if not _feature_mismatches(adjective, candidate, ("case", "number", "gender")):
                    score += 0.35
                    break
        if candidate.part_of_speech == "adjective":
            for noun in next_options:
                if noun.part_of_speech != "noun":
                    continue
                if not _feature_mismatches(candidate, noun, ("case", "number", "gender")):
                    score += 0.45
                    break
            if not likely_finite_predicate and not expected and next_has_noun:
                score += 0.34 if candidate.case == "nominative" else -0.06
        from debilgi.config import thought_reading_enabled

        if thought_reading_enabled():
            score += _by_form_and_place(index, candidate, alternatives)
            if candidate.part_of_speech == "preposition" and candidate.score > 0.9 and any(
                    r.case in self.expected_cases(surface) for r in next_options):
                score += 1.20  # «все по домам пошли»: what it calls for stands after it
        return score

    def near_known_words(self, word: str) -> tuple[str, ...]:
        """Known words one edit away: an unknown word with such neighbours looks like a typo."""
        word = normalize_word(word)
        if self._analyzer is None or not 5 <= len(word) <= 32:
            return ()
        return tuple(sorted(
            candidate for candidate in _single_edit_candidates(word)
            if candidate[:1] == word[:1]
            and fuzzy_match_allowed(word, candidate)
            and self._analyzer.word_is_known(candidate)
        ))

    def has_known_neighbour(self, word: str) -> bool:
        """The word is one keystroke away from a word the dictionary knows (a likely typo)."""

        normalized = normalize_word(word)
        if self._analyzer is None or len(normalized) < 4:
            return False
        return any(
            candidate[:1] == normalized[:1] and self._analyzer.word_is_known(candidate)
            for candidate in _single_edit_candidates(normalized)
        )

    def _spelling_correction(self, word: str) -> str | None:
        if self._analyzer is None or not 5 <= len(word) <= 32:
            return None
        candidates = {
            candidate
            for candidate in _single_edit_candidates(word)
            if candidate[:1] == word[:1]
            and fuzzy_match_allowed(word, candidate)
            and self._analyzer.word_is_known(candidate)
        }
        if len(candidates) == 1:
            return next(iter(candidates))
        # «прделожил»: of several, the one with all its letters, only two of them out of place,
        # if people do say that one and none of the others («стеклой» may well be «стеклом»)
        swapped = [one for one in candidates if sorted(one) == sorted(word)]
        if len(swapped) == 1 and len(word) >= _LONG_ENOUGH and self._is_said(
                swapped[0]) and not any(
                self._is_said(one) for one in candidates if one != swapped[0]):
            return swapped[0]
        if candidates:
            spelling_logger.info(
                "word=%r correction=none reason=ambiguous_single_edit candidates=%s",
                word,
                tuple(sorted(candidates)[:20]),
            )
        return None

    def _productive_ka_form_is_plausible(
        self,
        word: str,
        parsed: list[Any],
    ) -> bool:
        """Preserve colloquial ``base + ка`` nouns such as ``мусорку``."""

        if self._analyzer is None or not word.endswith("ку") or len(word) < 5:
            return False
        base = word[:-2]
        expected_lemma = f"{word[:-1]}а"
        if not self._analyzer.word_is_known(base):
            return False
        return any(
            str(item.normal_form) == expected_lemma
            and str(item.tag.POS) == "NOUN"
            and "femn" in item.tag
            and "accs" in item.tag
            for item in parsed
        )

    def inflect(self, word: str, **features: str) -> str | None:
        if self._analyzer is None:
            return None
        normalized_word = normalize_word(word)
        readings = self._analyzer.parse(normalized_word)
        # The input of the realization layer is a lemma.  Pymorphy can also
        # parse that spelling as an already-inflected form of another lemma
        # (``носок`` is both the lemma for a sock and genitive plural of
        # ``носка``).  Prefer analyses whose normal form is the requested
        # lemma, otherwise generation silently changes the concept.
        lemma_readings = tuple(
            reading for reading in readings if reading.normal_form == normalized_word
        )
        if (like := self._changed_like_known_ones(normalized_word, readings, features)):
            return like[:1].upper() + like[1:] if word[:1].isupper() else like
        if lemma_readings:
            readings = lemma_readings
        else:
            from debilgi.config import thought_whole_line_enabled

            if thought_whole_line_enabled():
                # «Петрова» is given as she is named, not as the genitive of «Петров»
                readings = tuple(r for r in readings if "nomn" in r.tag) or readings
        if len({"Fixd" in r.tag for r in readings if "NOUN" in r.tag}) > 1 and not any(
                {"Name", "Surn", "Patr"} & r.tag.grammemes for r in readings):
            # («бак» is a tank that changes before it is a short word that does not)
            readings = tuple(sorted(readings, key=lambda r: "Fixd" in r.tag))
        if normalized_word.endswith("ка"):
            productive_feminine = tuple(
                reading
                for reading in readings
                if str(reading.tag.POS) == "NOUN"
                and "femn" in reading.tag
                and "Fixd" not in reading.tag
            )
            if productive_feminine:
                readings = (
                    *productive_feminine,
                    *(reading for reading in readings if reading not in productive_feminine),
                )
        grammemes: set[str] = set()
        for name, value in features.items():
            normalized = value.casefold()
            if name == "case":
                grammemes.add(CASE_GRAMMEMES.get(normalized, normalized))
            else:
                grammemes.add(FEATURE_GRAMMEMES.get(normalized, normalized))
        for reading in readings:
            inflected = reading.inflect(grammemes)
            if inflected is not None:
                result = str(inflected.word)
                # Pymorphy normalizes every output to lowercase.  That is
                # correct for lexical comparison but not for realization:
                # geographical names, people and organizations must retain
                # the proper-name signal supplied by the semantic layer.
                if word[:1].isupper():
                    result = result[:1].upper() + result[1:]
                return result
        return None

    def _changed_like_known_ones(self, word: str, readings, features) -> str | None:
        """The form of a new thing no guess has as a word of its own («гилнам» as «слон»)."""
        from debilgi.config import thought_loose_enabled

        if not thought_loose_enabled() or not set(features) <= {"case", "number"} or (
                len(word) < 4) or not _OWN_LETTERS.fullmatch(word) or (
                self._analyzer.word_is_known(word)) or any(
                r.normal_form == word and str(r.tag.POS) == "NOUN" for r in readings):
            return None
        stem = word[:-1] if word[-1] == "а" else word
        like = next((w for w in _DECLINED_LIKE if (w[-1] == "а") == (word[-1] == "а")
                     and stem[-1] not in _VOWELS
                     and _class(w.rstrip("а")[-1]) == _class(stem[-1])), None)
        form = like and self.inflect(like, **features)
        own = like and like.rstrip("а")
        return stem + form[len(own):] if form and form.startswith(own) else None

    def lemma(self, word: str) -> str:
        reading = self.best(word)
        return reading.lemma if reading else normalize_word(word)

    def role(self, word: str) -> str | None:
        reading = self.best(word)
        return reading.part_of_speech if reading else None

    @staticmethod
    def expected_cases(preposition: str) -> frozenset[str]:
        return PREPOSITION_CASES.get(normalize_word(preposition), frozenset())

    def _preposition_issues(
        self,
        tokens: tuple[str, ...],
        readings: tuple[MorphologicalReading | None, ...],
    ) -> tuple[GrammarIssue, ...]:
        issues: list[GrammarIssue] = []
        for index, token in enumerate(tokens[:-1]):
            expected = self.expected_cases(token)
            if not expected:
                continue
            target_index = next(
                (
                    following
                    for following in range(index + 1, min(len(tokens), index + 5))
                    if readings[following]
                    and readings[following].part_of_speech in {"noun", "pronoun"}
                ),
                None,
            )
            if target_index is None:
                continue
            actual = readings[target_index].case
            if actual is not None and actual not in expected:
                issues.append(
                    GrammarIssue(
                        kind="preposition_case",
                        token_index=target_index,
                        message=f"{token} requires {', '.join(sorted(expected))}",
                        expected=tuple(sorted(expected)),
                        actual=actual,
                    )
                )
        return tuple(issues)

    def _agreement_issues(
        self,
        tokens: tuple[str, ...],
        readings: tuple[MorphologicalReading | None, ...],
    ) -> tuple[GrammarIssue, ...]:
        issues: list[GrammarIssue] = []
        for index in range(len(tokens) - 1):
            left, right = readings[index], readings[index + 1]
            if left is None or right is None:
                continue
            if left.part_of_speech == "adjective" and right.part_of_speech == "noun":
                mismatches = _feature_mismatches(left, right, ("case", "number", "gender"))
                if mismatches:
                    issues.append(
                        GrammarIssue(
                            kind="adjective_noun_agreement",
                            token_index=index,
                            message=f"{tokens[index]} does not agree with {tokens[index + 1]}",
                            expected=tuple(mismatches),
                        )
                    )
        subject = next(
            (
                (index, reading)
                for index, reading in enumerate(readings)
                if reading
                and reading.part_of_speech in {"noun", "pronoun"}
                and reading.case == "nominative"
            ),
            None,
        )
        verb = next(
            (
                (index, reading)
                for index, reading in enumerate(readings)
                if reading and reading.part_of_speech == "verb"
            ),
            None,
        )
        if subject and verb and subject[0] < verb[0]:
            mismatches = _feature_mismatches(subject[1], verb[1], ("number",))
            if verb[1].tense == "past":
                mismatches.extend(_feature_mismatches(subject[1], verb[1], ("gender",)))
            if mismatches:
                issues.append(
                    GrammarIssue(
                        kind="subject_verb_agreement",
                        token_index=verb[0],
                        message=f"{tokens[subject[0]]} does not agree with {tokens[verb[0]]}",
                        expected=tuple(dict.fromkeys(mismatches)),
                    )
                )
        return tuple(issues)


def _capitals(text: str, tokens) -> frozenset[int]:
    """The words of a line written with a capital."""
    found, cursor, low = set(), 0, text.casefold()
    for i, token in enumerate(tokens):
        at = low.find(token.casefold(), cursor)
        if at < 0:
            continue
        cursor = at + len(token)
        if text[at:at + 1].isupper():
            found.add(i)
    return frozenset(found)


def _double_names(text: str, tokens) -> frozenset[int]:
    """«Прокудин-Горский», «Ллойд-Уэббер»: words with a capital after their hyphen too."""
    double = {found[0].casefold() for found in _DOUBLE.finditer(text)}
    return frozenset(i for i, token in enumerate(tokens) if token.casefold() in double)


_DOUBLE = re.compile(r"\b[^\W\d_a-zа-яё][^\W\d_]+-[^\W\d_a-zа-яё][^\W\d_]+")


def _nearest_verb(
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
    index: int,
    *,
    direction: int,
    maximum_distance: int,
    require_transitive: bool,
) -> tuple[int, MorphologicalReading] | None:
    for distance in range(1, maximum_distance + 1):
        candidate_index = index + direction * distance
        if not 0 <= candidate_index < len(alternatives):
            break
        verbs = tuple(
            reading
            for reading in alternatives[candidate_index]
            if reading.part_of_speech == "verb"
            and (
                ("tran" in reading.grammemes)
                if require_transitive
                else ("INFN" not in reading.grammemes)
            )
        )
        if verbs:
            return candidate_index, max(verbs, key=lambda reading: reading.score)
    return None


def _asks_what(index: int, tokens, alternatives) -> bool:
    """(``DEBILGI_THOUGHT_READING``) «что» opens a question (first, or after «а»/«и»/«ну»), the
    line ends with «?», and a finite verb follows. Off: ``False``."""
    from debilgi.config import thought_reading_enabled

    if not thought_reading_enabled() or not tokens or tokens[-1] != "?":
        return False
    before = [normalize_word(t) for t in tokens[:index] if t[:1].isalnum()]
    if any(w not in {"а", "и", "ну"} for w in before):
        return False
    return any(r.part_of_speech == "verb" and "INFN" not in r.grammemes
               for options in alternatives[index + 1:] for r in options)


def _object_asked_before(index: int, tokens, alternatives) -> bool:
    """(``DEBILGI_THOUGHT_READING``) an opening «что» or «кого» of a question stands before this
    word, with a finite verb between them."""
    for at in range(index):
        word = normalize_word(tokens[at])
        if word == "кого" or (word == "что" and _asks_what(at, tokens, alternatives)):
            from debilgi.config import thought_reading_enabled

            return thought_reading_enabled() and tokens[-1] == "?" and any(
                r.part_of_speech == "verb" and "INFN" not in r.grammemes
                for options in alternatives[at + 1:index] for r in options)
    return False


def _governs_next(index: int, alternatives) -> bool:
    """(``DEBILGI_THOUGHT_READING``) the word reads also as a preposition and the next word reads
    in an oblique case it could stand in: «есть дом в Москве», where the letter-noun «в» is no
    second thing that exists. Off: ``False``."""
    from debilgi.config import thought_reading_enabled

    if not thought_reading_enabled() or index + 1 >= len(alternatives):
        return False
    if not any(r.part_of_speech == "preposition" for r in alternatives[index]):
        return False
    return any(r.part_of_speech in {"noun", "pronoun", "adjective"} and r.case not in {
        None, "nominative"} for r in alternatives[index + 1])


@_once_a_line
def _has_likely_finite_predicate(
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> bool:
    """Ignore low-probability verb guesses when identifying a nominal clause."""

    return any(
        reading.part_of_speech in {"verb", "predicate"}
        and "INFN" not in reading.grammemes
        and (reading.score >= 0.45 or len(options) == 1)
        for options in alternatives
        for reading in options
    )


def _infinitive_governor(
    index: int,
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> tuple[int, MorphologicalReading] | None:
    for previous in range(index - 1, max(-1, index - 4), -1):
        candidates = tuple(
            reading
            for reading in alternatives[previous]
            if reading.lemma in _INFINITIVE_GOVERNOR_LEMMAS
            and (
                reading.part_of_speech == "predicate"
                or (reading.part_of_speech == "verb" and "INFN" not in reading.grammemes)
                or reading.lemma == "должный"
            )
        )
        if candidates:
            return previous, max(candidates, key=lambda reading: reading.score)
        if any(reading.part_of_speech in {"noun", "pronoun"} for reading in alternatives[previous]):
            break
    return None


def _subject_agreement_features(
    predicate_index: int,
    tokens: tuple[str, ...],
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> dict[str, str]:
    """Infer only robust overt-subject features before a predicate candidate."""

    start = max(0, predicate_index - 5)
    for index in range(predicate_index - 1, start - 1, -1):
        if RussianMorphology.expected_cases(tokens[index]):
            continue
        nominatives = tuple(
            reading
            for reading in alternatives[index]
            if reading.part_of_speech in {"noun", "pronoun"}
            and reading.case == "nominative"
            and reading.score >= 0.08
        )
        if nominatives:
            subject = max(nominatives, key=lambda reading: reading.score)
            return {
                name: value
                for name in ("number", "gender", "person")
                if (value := getattr(subject, name)) is not None
            }

        # Cardinal numerals govern a genitive nominal but the whole phrase is
        # normally plural for predicate agreement: ``два кота пришли``.
        genitives = tuple(
            reading
            for reading in alternatives[index]
            if reading.part_of_speech == "noun" and reading.case == "genitive"
        )
        previous_is_cardinal = bool(
            index > start
            and any(reading.part_of_speech == "number" for reading in alternatives[index - 1])
        )
        if genitives and previous_is_cardinal:
            return {"number": "plural"}
    return {}


def _predicate_agreement_score(
    candidate: MorphologicalReading,
    subject_features: dict[str, str],
) -> float:
    score = 0.0
    for feature, reward in (("number", 0.64), ("person", 0.42)):
        subject_value = subject_features.get(feature)
        predicate_value = getattr(candidate, feature)
        if subject_value is not None and predicate_value is not None:
            score += reward if subject_value == predicate_value else -reward
    if candidate.tense == "past":
        subject_gender = subject_features.get("gender")
        if subject_gender is not None and candidate.gender is not None:
            score += 0.34 if subject_gender == candidate.gender else -0.34
    if "impr" in candidate.grammemes and subject_features.get("person") not in {None, "second"}:
        score -= 0.52
    return score


def _governing_preposition_cases(
    morphology: RussianMorphology,
    index: int,
    tokens: tuple[str, ...],
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
) -> frozenset[str]:
    """Return cases only when the token belongs to that prepositional phrase.

    The old four-token lookback made ``у тебя носки`` treat both ``тебя`` and
    ``носки`` as governed by ``у``.  A preceding noun or pronoun closes the
    phrase; adjectives may remain between a preposition and its noun.
    """

    for previous in range(index - 1, max(-1, index - 5), -1):
        expected = morphology.expected_cases(tokens[previous])
        if expected:
            blocked = any(
                any(
                    reading.part_of_speech in {"noun", "pronoun"}
                    for reading in alternatives[between]
                )
                for between in range(previous + 1, index)
            )
            return frozenset() if blocked else expected
        if any(
            reading.part_of_speech == "verb" and "INFN" not in reading.grammemes
            for reading in alternatives[previous]
        ):
            break
    return frozenset()


def _asked_by_preposition(morphology, index: int, tokens, alternatives) -> frozenset[str]:
    """The cases a preposition asks of the word it brings: past a number and past every word that
    may describe («в это гуано», «на 10 постов»)."""
    for previous in range(index - 1, max(-1, index - 5), -1):
        expected = morphology.expected_cases(tokens[previous])
        if expected:
            return expected if tokens[index - 1] == tokens[previous] or not (
                tokens[index - 1][:1].isdigit()) else frozenset({*expected, "genitive"})
        if not tokens[previous][:1].isdigit() and not any(
                r.part_of_speech in {"adjective", "participle"} for r in alternatives[previous]):
            break
    return frozenset()


def _has_nominative_argument(
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
    *,
    excluded_index: int,
    start: int,
    end: int,
) -> bool:
    return any(
        index != excluded_index
        and any(
            reading.part_of_speech in {"noun", "pronoun"} and reading.case == "nominative"
            for reading in alternatives[index]
        )
        for index in range(start, end)
    )


class MorphologyRepository:
    def __init__(self, database: Database, morphology: RussianMorphology | None = None) -> None:
        from debilgi.language.addressing import DEFAULT_ADDRESSING

        self._database = database
        self.morphology = morphology or RussianMorphology()
        self.addressing = DEFAULT_ADDRESSING

    async def observe(self, event: Event) -> None:
        if event.event_type not in _MESSAGE_TYPES or event.payload.get("author_is_bot") is True:
            return
        if event.payload.get("suppress_full_parse") is True:
            return
        content = event.payload.get("content")
        if not isinstance(content, str) or not content.strip():
            return
        analysis = self.morphology.analyze_sentence(content)
        addressing = self.addressing.analyze(content)
        address_indices = {
            index
            for span in addressing.addresses
            for index in range(span.token_start, span.token_end)
        }
        observed_at = event.utc_timestamp.isoformat()
        morphology_rows = []
        roles: list[str] = []
        cases: list[str] = []
        for index, (token, reading) in enumerate(
            zip(analysis.tokens, analysis.readings, strict=True)
        ):
            if reading is None:
                continue
            is_address = index in address_indices
            roles.append("address" if is_address else reading.part_of_speech or "content")
            if is_address:
                cases.append("vocative")
            elif reading.case:
                cases.append(reading.case)
            features = reading.features()
            if is_address:
                features["syntactic_role"] = "address"
            morphology_rows.append(
                (
                    event.guild_id,
                    token,
                    reading.lemma,
                    reading.part_of_speech,
                    json.dumps(features, ensure_ascii=False, sort_keys=True),
                    reading.score,
                    observed_at,
                    observed_at,
                )
            )
        pattern_key = hashlib.sha256("|".join(roles).encode("utf-8")).hexdigest()[:24]
        async with self._database.transaction() as connection:
            if morphology_rows:
                await connection.executemany(
                    """INSERT INTO language_morphology_observations (
                        guild_id, surface_form, lemma, part_of_speech,
                        grammatical_features_json, confidence, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (
                        guild_id, surface_form, lemma, grammatical_features_json
                    ) DO UPDATE SET
                        occurrence_count = occurrence_count + 1,
                        confidence = MAX(confidence, excluded.confidence),
                        last_seen_at = excluded.last_seen_at""",
                    morphology_rows,
                )
            if roles:
                await connection.execute(
                    """INSERT INTO language_grammar_patterns (
                        guild_id, pattern_key, roles_json, cases_json,
                        confidence, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (guild_id, pattern_key) DO UPDATE SET
                        occurrence_count = occurrence_count + 1,
                        confidence = MIN(0.98, confidence + 0.01),
                        updated_at = excluded.updated_at""",
                    (
                        event.guild_id,
                        pattern_key,
                        json.dumps(roles, ensure_ascii=False),
                        json.dumps(cases, ensure_ascii=False),
                        analysis.confidence,
                        observed_at,
                    ),
                )


def _reading(
    surface: str,
    parsed: Any,
    *,
    corrected_form: str | None = None,
) -> MorphologicalReading:
    raw_case = str(parsed.tag.case) if parsed.tag.case else None
    raw_score = float(parsed.score)
    return MorphologicalReading(
        surface_form=surface,
        lemma=str(parsed.normal_form),
        part_of_speech=(
            POS_NAMES.get(str(parsed.tag.POS))
            if parsed.tag.POS
            else "number"
            if "NUMB" in parsed.tag.grammemes
            else None
        ),
        case=CASE_NAMES.get(raw_case, raw_case) if raw_case else None,
        number=_feature_name(getattr(parsed.tag, "number", None)),
        gender=_feature_name(getattr(parsed.tag, "gender", None)),
        tense=_feature_name(getattr(parsed.tag, "tense", None)),
        person=_feature_name(getattr(parsed.tag, "person", None)),
        animacy=_feature_name(getattr(parsed.tag, "animacy", None)),
        aspect=_feature_name(getattr(parsed.tag, "aspect", None)),
        mood=_feature_name(getattr(parsed.tag, "mood", None)),
        voice=_feature_name(getattr(parsed.tag, "voice", None)),
        transitivity=_feature_name(getattr(parsed.tag, "transitivity", None)),
        # Pymorphy assigns probabilities to productive guesses too.  A guessed
        # neologism can therefore receive 1.0 even though only its suffix was
        # recognized.  Keep the hypothesis, but never expose it as dictionary
        # certainty to downstream semantic reasoning.
        score=raw_score if parsed.is_known else min(raw_score, 0.38),
        grammemes=frozenset(str(item) for item in parsed.tag.grammemes),
        corrected_form=corrected_form,
        is_known=bool(parsed.is_known),
    )


# («DLL», «Windows», «iPhone» in a Russian line)
_FOREIGN_RE = re.compile(r"[a-z][a-z0-9'’-]+", re.IGNORECASE)  # (the «D» of «:D» is no word)


def _foreign_enabled() -> bool:
    from debilgi.config import thought_heard_enabled

    return thought_heard_enabled()


def _foreign_readings(word: str) -> tuple[MorphologicalReading, ...]:
    """A word in other letters names something and is not declined, as «пальто» is not."""
    return tuple(MorphologicalReading(
        word, word, "noun", case, "singular", "masculine", None, None, "inanimate", None, None,
        None, None, score, frozenset({"LATN", "Fixd", "NOUN", "inan", "masc", "sing"}),
        is_known=False) for case, score in (
            ("nominative", .3), ("accusative", .2), ("genitive", .2), ("prepositional", .1),
            ("instrumental", .1), ("dative", .1)))


def _numeric_reading(surface: str) -> MorphologicalReading:
    numeric_kind = (
        "percentage"
        if surface.endswith(("%", "‰"))
        else ("real" if "." in surface or "," in surface else "integer")
    )
    return MorphologicalReading(
        surface_form=surface,
        lemma=surface,
        part_of_speech="number",
        case=None,
        number=None,
        gender=None,
        tense=None,
        person=None,
        animacy=None,
        aspect=None,
        mood=None,
        voice=None,
        transitivity=None,
        score=0.99,
        grammemes=frozenset({"NUMB", "LITR", numeric_kind}),
        is_known=True,
    )


# two letters out of place tell a slip only in a word this long: a short one is as likely a word of
# its own («винда» — «видна», «репак» — «репка»)
_LONG_ENOUGH = 7


def _single_edit_candidates(word: str) -> frozenset[str]:
    candidates: set[str] = set()
    for index in range(len(word)):
        candidates.add(word[:index] + word[index + 1 :])
    for index in range(len(word) - 1):
        candidates.add(word[:index] + word[index + 1] + word[index] + word[index + 2 :])
    for index, original in enumerate(word):
        candidates.update(
            word[:index] + character + word[index + 1 :]
            for character in _RUSSIAN_ALPHABET
            if character != original
        )
    for index in range(len(word) + 1):
        candidates.update(
            word[:index] + character + word[index:] for character in _RUSSIAN_ALPHABET
        )
    candidates.discard(word)
    return frozenset(candidates)


def _reading_log_value(reading: MorphologicalReading) -> tuple[object, ...]:
    return (
        reading.lemma,
        reading.part_of_speech,
        reading.case,
        reading.number,
        round(reading.score, 4),
    )


def _selection_reason(
    index: int,
    chosen: MorphologicalReading,
    tokens: tuple[str, ...],
    alternatives: tuple[tuple[MorphologicalReading, ...], ...],
    score: float,
) -> str:
    for previous in range(max(0, index - 4), index):
        expected = RussianMorphology.expected_cases(tokens[previous])
        if expected and chosen.case in expected:
            return "grammatical_context:preposition_case"
    previous_options = alternatives[index - 1] if index > 0 else ()
    next_options = alternatives[index + 1] if index + 1 < len(alternatives) else ()
    if chosen.part_of_speech == "verb" and (
        any(
            item.part_of_speech == "pronoun" and item.case == "nominative"
            for item in previous_options
        )
        or any(item.part_of_speech == "noun" and item.case == "accusative" for item in next_options)
    ):
        return "grammatical_context:verb_frame"
    if chosen.part_of_speech == "noun" and any(
        item.part_of_speech == "adjective" for item in previous_options
    ):
        return "grammatical_context:adjective_agreement"
    if chosen.lemma == normalize_word(tokens[index]):
        return "exact_surface_lemma"
    return f"probability_fallback:{score:.4f}"


def _feature_name(value: Any) -> str | None:
    if value is None:
        return None
    aliases = {
        "sing": "singular",
        "plur": "plural",
        "masc": "masculine",
        "femn": "feminine",
        "neut": "neuter",
        "pres": "present",
        "past": "past",
        "futr": "future",
        "1per": "first",
        "2per": "second",
        "3per": "third",
        "anim": "animate",
        "inan": "inanimate",
        "perf": "perfective",
        "impf": "imperfective",
        "indc": "indicative",
        "impr": "imperative",
        "actv": "active",
        "pssv": "passive",
        "tran": "transitive",
        "intr": "intransitive",
    }
    raw = str(value)
    return aliases.get(raw, raw)


def _feature_mismatches(
    left: MorphologicalReading,
    right: MorphologicalReading,
    features: tuple[str, ...],
) -> list[str]:
    mismatches: list[str] = []
    for feature in features:
        left_value = getattr(left, feature)
        right_value = getattr(right, feature)
        if left_value is not None and right_value is not None and left_value != right_value:
            mismatches.append(feature)
    return mismatches


class MorphologyBackend(Protocol):
    def parse_word(self, word: str) -> tuple[MorphologicalReading, ...]: ...
    def best(self, word: str) -> MorphologicalReading | None: ...
    def guessed(self, word: str) -> tuple[MorphologicalReading, ...]: ...
    def knows(self, word: str) -> bool: ...
    def reading_in_context(self, word: str, context: str | None) -> MorphologicalReading | None: ...
    def inflect(self, word: str, **features: str) -> str | None: ...


class MorphologyFacade(RussianMorphology):
    """One immutable backend selection per instance (also isolates sentence caches).

    Pass a trained snapshot explicitly. An empty installation always falls back to
    the incumbent. Comparison logs contain neither input text nor candidate strings.
    """
    def __init__(self, backend: MorphologyBackend | None = None, mode: str = "pymorphy"):
        super().__init__()
        if mode not in {"pymorphy", "shadow", "adaptive_guessed"}:
            raise ValueError(mode)
        self._mode = mode
        self._backend = backend
        self._baseline = RussianMorphology() if backend and mode != "pymorphy" else None

    def _route(self, method, word, *args, **kwargs):
        old = self._baseline
        if old is None:
            return getattr(super(), method)(word, *args, **kwargs)
        if self._mode == "adaptive_guessed":
            if method in {"inflect", "knows"} or old.knows(word):
                return getattr(old, method)(word, *args, **kwargs)
            return getattr(self._backend, method)(word, *args, **kwargs)

        result = getattr(old, method)(word, *args, **kwargs)
        try:
            candidate = getattr(self._backend, method)(word, *args, **kwargs)
            if result != candidate:
                morphology_logger.info("shadow disagreement method=%s", method)
        except Exception:
            morphology_logger.warning("shadow unavailable method=%s", method)
        return result

    def parse_word(self, word: str) -> tuple[MorphologicalReading, ...]:
        return self._route("parse_word", word)

    def best(self, word: str) -> MorphologicalReading | None:
        return self._route("best", word)

    def guessed(self, word: str) -> tuple[MorphologicalReading, ...]:
        return self._route("guessed", word)

    def knows(self, word: str) -> bool:
        return self._route("knows", word)

    def reading_in_context(self, word: str, context: str | None) -> MorphologicalReading | None:
        return self._route("reading_in_context", word, context)

    def inflect(self, word: str, **features: str) -> str | None:
        return self._route("inflect", word, **features)


def configured_morphology() -> RussianMorphology:
    mode = os.getenv("DEBILGI_MORPHOLOGY_BACKEND", "pymorphy")
    if mode == "pymorphy":
        return RussianMorphology()
    from debilgi.language.adaptive_morphology import AdaptiveBackend, MorphTool

    tool = MorphTool()
    if path := os.getenv("DEBILGI_MORPHOLOGY_LESSON"):
        tool.load(path)
    return MorphologyFacade(AdaptiveBackend(tool) if tool.epoch else None, mode)


DEFAULT_MORPHOLOGY = configured_morphology()


# --- Deixis: смена лица говорящий↔адресат -------------------------------------------------
# Закрытая парадигма задаётся клетками (лицо, число); смена лица — это операция над признаками
# (первое↔второе при том же числе), а не перечень пар «форма→форма». Лицо у местоимения — из
# морфологического разбора леммы (NPRO + 1per/2per). Притяжательные pymorphy лица не несут, поэтому
# их клетка определяется якорем клетки; падеж, род и число словоформы ставит реализатор по лемме.
_PERSON_FEATURE = {"1per": "first", "2per": "second"}
_NUMBER_FEATURE = {"sing": "singular", "plur": "plural"}
DEIXIS_CELLS: dict[tuple[str, str], tuple[str, str]] = {
    ("first", "singular"): ("я", "мой"),
    ("second", "singular"): ("ты", "твой"),
    ("first", "plural"): ("мы", "наш"),
    ("second", "plural"): ("вы", "ваш"),
}
_SWAPPED_PERSON = {"first": "second", "second": "first"}


@lru_cache(maxsize=512)
def person_cell(lemma: str) -> tuple[str, str, str] | None:
    """(лицо, число, вид) личного или притяжательного местоимения по лемме; иначе None.

    Вид: ``personal`` — по тегам NPRO+1per/2per; ``possessive`` — прилагательное-Apro, чья лемма
    является якорем притяжательного для клетки парадигмы.
    """
    analyzer = DEFAULT_MORPHOLOGY._analyzer
    if analyzer is None:
        return None
    for parse in analyzer.parse(lemma):
        if parse.normal_form != lemma:
            continue
        tag = parse.tag
        if "NPRO" in tag:
            person = next((_PERSON_FEATURE[g] for g in tag.grammemes if g in _PERSON_FEATURE), None)
            number = next((_NUMBER_FEATURE[g] for g in tag.grammemes if g in _NUMBER_FEATURE), None)
            if person and number:
                return person, number, "personal"
        if "Apro" in tag and "ADJF" in tag:
            for (person, number), (_, possessive) in DEIXIS_CELLS.items():
                if possessive == lemma:
                    return person, number, "possessive"
    return None


def deictic_counterpart(
    lemma: str, *, possessives: bool = True, inclusive_possessives: bool = True
) -> str | None:
    """Лемма того же вида и числа с противоположным лицом (говорящий↔адресат).

    ``possessives=False`` — только личные местоимения. ``inclusive_possessives=False`` —
    множественные
    притяжательные не меняются: «наш» может включать или не включать собеседника, и без сигнала в
    контексте смена лица была бы выдумкой (решение В2).
    """
    cell = person_cell(lemma)
    if cell is None:
        return None
    person, number, kind = cell
    if kind == "possessive" and (
        not possessives or (number == "plural" and not inclusive_possessives)
    ):
        return None
    target = DEIXIS_CELLS.get((_SWAPPED_PERSON[person], number))
    if target is None:
        return None
    return target[0] if kind == "personal" else target[1]


def deictic_person(person: str | None, number: str | None) -> str | None:
    """Лемма личного местоимения клетки (лицо, число) — для подлежащего по лицу глагола."""
    cell = DEIXIS_CELLS.get((person, number))  # type: ignore[arg-type]
    return cell[0] if cell else None


def _finite_verb(options) -> MorphologicalReading | None:
    return next((r for r in options if r.part_of_speech == "verb"
                 and "INFN" not in r.grammemes and r.number), None)


def _by_form_and_place(index, candidate, alternatives) -> float:
    """(``DEBILGI_THOUGHT_READING``) What form and place say where the dictionary has no answer.

    A word the dictionary does not know, standing before a verb that nothing else before it
    can agree with, is that verb's subject: of its guessed readings the one that agrees with
    the verb (nominative, the verb's number) is taken («зурбы светятся», not «of a зурба»).
    A word that may be an adverb or an adjective, right before a verb (past «не»), says how
    the doing goes rather than describing a thing («больше не думает»), unless a noun follows
    for it to describe. Grammar alone: no word is named."""
    options = alternatives[index]
    if candidate.part_of_speech != "adverb" and (
            candidate.part_of_speech != "noun" or any(r.is_known for r in options)):
        return 0.0
    after = [i for i in range(index + 1, len(alternatives)) if alternatives[i]
             and not any(r.lemma == "не" for r in alternatives[i])]
    if (candidate.part_of_speech == "adverb" and after
            and any(r.part_of_speech == "adjective" for r in options)):
        # an adjective describes a thing, never a doing: by a verb the adverb reading stands
        nxt = alternatives[after[0]]
        if _finite_verb(nxt) is not None and not any(r.part_of_speech == "noun" for r in nxt):
            return 0.75
    if options and not any(r.is_known for r in options) and candidate.part_of_speech == "noun":
        verb_at = next((i for i in after if _finite_verb(alternatives[i]) is not None
                        and any(r.is_known for r in alternatives[i])), None)
        if verb_at is None:
            return 0.0
        verb = _finite_verb(alternatives[verb_at])
        rival = any(r.part_of_speech in {"noun", "pronoun"} and r.case == "nominative"
                    and r.is_known for i in range(verb_at) if i != index
                    for r in alternatives[i])
        if not rival and candidate.case == "nominative" and candidate.number == verb.number:
            return 0.5
    return 0.0
