"""(``DEBILGI_THOUGHT_PARTS``) When and how long, told by words that stand in the forms of a thing
done to or of a place («купила 2 билета 7 мая», «принял Олю во вторник», «не писал уже неделю»).
Such a piece is found by its own words and read as one: the rest of the line is read without it,
and it stays with the thought word for word in the role ``time``."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY

TIME = "time"
# the calendar of the language: what time is counted in, and what its days and months are called
_UNITS = frozenset({"секунда", "минута", "час", "день", "сутки", "неделя", "месяц", "год",
                    "полчаса", "полгода", "лето", "век", "десятилетие", "столетие", "тысячелетие"})
_MONTHS = frozenset({"январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
                     "сентябрь", "октябрь", "ноябрь", "декабрь"})
_DAYS = frozenset({"понедельник", "вторник", "среда", "четверг", "пятница", "суббота",
                   "воскресенье", "выходной", "будни"})
_PARTS_OF_DAY = frozenset({"утро", "вечер", "ночь", "полдень", "полночь"})
_SEASONS = frozenset({"зима", "весна", "осень"})
_CALENDAR = _UNITS | _MONTHS | _DAYS | _PARTS_OF_DAY | _SEASONS
# what a stretch of time has parts by: «с начала XIX века», «в конце мая»
_PARTS_OF_SPAN = frozenset({"начало", "середина", "конец", "половина"})
# the closed class of words that say when all by themselves
_ADVERBS = frozenset({
    "вчера", "сегодня", "завтра", "позавчера", "послезавтра", "сейчас", "теперь", "тогда",
    "недавно", "давно", "скоро", "сначала", "сперва", "потом",
    "рано", "поздно", "всегда", "никогда", "иногда",
    "часто", "редко", "днём", "днем"})
_TIMES = "раз"
# the cases in which a preposition makes a word of the calendar tell the time; the others
# («о пятнице», «без недели») make it what is talked of
_WITH = {"в": {"accusative", "prepositional"}, "на": {"accusative", "prepositional"},
         "через": {"accusative"}, "за": {"accusative"}, "к": {"dative"}, "до": {"genitive"},
         "с": {"genitive"}, "после": {"genitive"}, "перед": {"instrumental"},
         "по": {"dative", "accusative", "prepositional"}, "под": {"accusative"},
         "около": {"genitive"}, "спустя": {"accusative"}, "накануне": {"genitive"},
         "течение": {"genitive"}}


def tells_time(word: str) -> bool:
    """«вчера», «зимой»: a word that answers «когда?» and not «как?»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return word in _ADVERBS or any(
        r.lemma in _CALENDAR and r.case == "instrumental"
        for r in DEFAULT_MORPHOLOGY.parse_word(word))


_SPELLED = {"во": "в", "ко": "к", "со": "с"}
_AT_AN_HOUR = frozenset({"в", "к", "до", "после", "с"})
_PARTS_OF_HOUR = frozenset({"половина", "четверть"})
_MANY = frozenset({"сколько", "столько", "много", "мало", "несколько", "оба", "обе"})
_NEARLY = frozenset({"уже", "почти", "примерно", "ещё", "еще", "целых", "около", "где-то"})
_COUNTED_BACK = frozenset({"тому", "назад", "спустя", "подряд"})
_WORD = re.compile(r"\d+(?:[:.,]\d+)*|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]")
_CLOCK = re.compile(r"[0-2]?\d:[0-5]\d")
_YEAR = re.compile(r"(?:1[5-9]|20)\d\d")
_ROMAN = re.compile(r"[IVXLХ]+")  # «XIX век», the Russian letter «Х» among them


@dataclass(frozen=True, slots=True)
class _Word:
    text: str
    start: int
    end: int
    readings: tuple

    @property
    def low(self) -> str:
        return self.text.casefold()

    def as_noun(self, lemmas=_CALENDAR):
        return [r for r in self.readings if r.part_of_speech == "noun" and r.lemma in lemmas]

    @property
    def counts(self) -> bool:
        """It says how many («7», «два», «пару», «несколько», «весь»)."""
        return self.text.isdigit() or self.low in {
            "пару", "пара", "несколько", "много", "сколько-то"} or any(
            r.part_of_speech == "number" for r in self.readings[:1])

    @property
    def describes(self) -> bool:
        return bool(_ROMAN.fullmatch(self.text)) or bool(self.readings) and (
            self.readings[0].part_of_speech in {"adjective", "participle"}
            or "Apro" in self.readings[0].grammemes) and self.readings[0].case is not None


def _words(text: str) -> list[_Word]:
    return [_Word(m[0], m.start(), m.end(), DEFAULT_MORPHOLOGY.parse_word(m[0].casefold())
                  if m[0][:1].isalpha() else ()) for m in _WORD.finditer(text)]


def time_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Where in a line of one doing it is said when and how long (start, end)."""
    words = _words(text)
    if not any(w.as_noun() or w.as_noun({_TIMES}) or _CLOCK.fullmatch(w.text)
               or _YEAR.fullmatch(w.text) or w.low in _AT_AN_HOUR or w.low in _SPELLED
               for w in words):
        return ()
    found, i = [], 0
    while i < len(words):
        end = _with_preposition(words, i) or _date(words, i) or _bare(words, i)
        if end is None:
            i += 1
            continue
        while end < len(words) and words[end].low in _COUNTED_BACK:
            end += 1  # «3 года назад», «две недели подряд»
        start = i
        while start and words[start - 1].low in _NEARLY and words[start - 1].low != "ещё":
            start -= 1
        if found and found[-1][1] >= start:
            found[-1] = (found[-1][0], end)
        else:
            found.append((start, end))
        i = end
    return tuple((words[a].start, words[b - 1].end) for a, b in found)


def _date(words, i) -> int | None:
    """«7 мая», «12 марта 2020 года», «с 1 по 5 июня»: a day of a month is no count of it."""
    if not (words[i].text.isdigit() and int(words[i].text) <= 31) or i + 1 >= len(words):
        return None
    if words[i + 1].low in {"по", "до", "-", "–", "—"} and i + 2 < len(words):
        return _date(words, i + 2)
    if not any(r.case == "genitive" for r in words[i + 1].as_noun(_MONTHS)):
        return None
    return _year(words, i + 2)


def _year(words, end) -> int:
    if end < len(words) and _YEAR.fullmatch(words[end].text):
        end += 1
        if end < len(words) and (words[end].as_noun({"год"}) or words[end].low == "г"):
            end += 1
            if end < len(words) and words[end - 1].low == "г" and words[end].text == ".":
                end += 1
    return end


def _phrase(words, i, cases, among=_CALENDAR) -> tuple[int, bool] | None:
    """The words that describe or count a word of the calendar, and the word: where it ends and
    whether anything is said of it."""
    at = i
    while at < len(words) and (words[at].counts or words[at].describes or (
            # «прошлого века»: before a word of the calendar it is no thing of its own
            at + 1 < len(words) and words[at + 1].as_noun(among) and any(
                r.part_of_speech == "adjective" and r.case in {
                    n.case for n in words[at + 1].as_noun(among)} for r in words[at].readings))
            ) and not (words[at].as_noun(among) and not words[at].describes):
        at += 1
    if at >= len(words):
        return None
    word, counted = words[at], any(w.counts for w in words[i:at])
    named = [r for r in word.as_noun(among | ({_TIMES} if at > i else frozenset()))
             if r.case in (cases | {"genitive"} if counted else cases)]
    if not named:
        return None
    if not counted and at > i and not any(
            r.case == n.case and r.number == n.number and (
                n.number == "plural" or r.gender in {None, n.gender})
            for n in named for r in words[at - 1].readings) and words[at - 1].text.isalpha() and (
                not _ROMAN.fullmatch(words[at - 1].text)):
        return None  # «Больной неделю не спал»: the ill one is no week
    if at == i and any(r.part_of_speech == "noun" and r.lemma not in among and r.case in cases
                       and r.score >= named[0].score for r in word.readings):
        return None  # «на часы», «в марта»: the word is another one as likely
    end = at + 1
    # «в 10 часов утра», «в мае прошлого года», «в день рождения»
    more = _phrase(words, end, {"genitive"}) if end < len(words) else None
    if more is not None and (more[1] or not counted or word.as_noun({"час"})):
        end = more[0]
    elif named[0].lemma == "день" and at == i and end < len(words) and any(
            r.part_of_speech == "noun" and r.case == "genitive" for r in words[end].readings[:1]):
        end += 1
    if named[0].lemma == "час" and end < len(words) and words[end].low == "пик":
        end += 1
    return _year(words, end), at > i


def _with_preposition(words, i) -> int | None:
    preposition = _SPELLED.get(words[i].low, words[i].low)
    at = i + 1
    if preposition == "в" and at < len(words) and words[at].low == "течение":
        preposition, at = "течение", at + 1
    cases = _WITH.get(preposition)
    if cases is None or at >= len(words):
        return None
    if _CLOCK.fullmatch(words[at].text):
        return at + 1
    if (day := _date(words, at)) is not None:
        return day
    if _YEAR.fullmatch(words[at].text) and at + 1 < len(words) and words[at + 1].low == "г":
        inside = at + 3 < len(words) and words[at + 2].text == "."  # «с 1978 г. в США»
        return at + 3 if inside else at + 2
    if _YEAR.fullmatch(words[at].text) and (at + 1 == len(words) or not any(
            r.part_of_speech == "noun" and r.lemma != "год" for r in words[at + 1].readings[:1])):
        return at + 2 if at + 1 < len(words) and words[at + 1].as_noun({"год"}) else at + 1
    while at < len(words) and words[at].low in _NEARLY:
        at += 1
    part = at  # «в самом конце мая», «во второй половине дня»
    while part < len(words) and words[part].describes:
        part += 1
    if part + 1 < len(words) and any(
            r.case in cases for r in words[part].as_noun(_PARTS_OF_SPAN)) and (
            of := _phrase(words, part + 1, {"genitive"})):
        return of[0]
    phrase = _phrase(words, at, cases)
    if phrase is None:
        # «в 10 утра», «к 8 вечера»
        if words[at].text.isdigit() if at < len(words) else False:
            part = at + 1 < len(words) and any(
                r.case == "genitive" for r in words[at + 1].as_noun(_PARTS_OF_DAY | {"день"}))
            if part:
                return at + 2
        return _hour(words, at, cases) if preposition in _AT_AN_HOUR else None
    end, said = phrase
    if preposition == "в" and not said and words[at].as_noun(_DAYS) and not any(
            r.case == "accusative" for r in words[at].as_noun(_DAYS)):
        return None  # «в среде»: not the day
    return end


def _hour(words, at, cases) -> int | None:
    """«в 6», «к шести», «до девяти», «в половине шестого»: a count with nothing counted, at the
    end of what is said."""
    if at >= len(words):
        return None
    word, end = words[at], at + 1
    if word.as_noun(_PARTS_OF_HOUR) and end < len(words) and words[end].describes and any(
            r.case == "genitive" and "Anum" in r.grammemes for r in words[end].readings):
        end += 1
    elif not (word.text.isdigit() and int(word.text) <= 24 or word.readings
              and word.low not in _MANY and any(
                  r.part_of_speech == "number" and r.case in cases for r in word.readings)):
        return None
    # «с девяти до шести»
    return end if end == len(words) or not words[end].text[:1].isalnum() or (
        words[end].low in _AT_AN_HOUR and _hour(words, end + 1, _WITH[words[end].low])) else None


def _bare(words, i) -> int | None:
    """With no preposition: how long («два часа», «весь день», «неделю») or how often («три
    раза», «каждый день»), when someone else does the doing and it is not what is talked of."""
    phrase = _phrase(words, i, {"accusative"}, _CALENDAR)
    if phrase is None or i and words[i - 1].readings and (
            words[i - 1].readings[0].part_of_speech == "preposition"):
        return None
    end, said = phrase
    head = words[end - 1]
    if not said and not head.as_noun(_UNITS):
        return None  # «люблю пятницу»
    if not said and end < len(words) and any(r.part_of_speech == "noun" and r.case == "genitive"
                                              for r in words[end].readings[:1]):
        return None  # «отметил день рождения»
    verbs = [r for w in words for r in w.readings[:1] if r.part_of_speech == "verb"
             and "INFN" not in r.grammemes]
    if len(verbs) != 1 or verbs[0].lemma == "быть":
        return None  # «Оле 20 лет», «это был весь день»
    own = verbs[0].features().get("person") in {"first", "second"}
    if own or any(_does(w) for k, w in enumerate(words) if not i <= k < end):
        return end
    if said and (verbs[0].number == "plural" or verbs[0].gender == "neuter"):
        return None  # «прошло два часа»
    # nobody else does it: «прошла неделя» tells of the week itself, «не писал неделю» does not
    return end if not any(r.case == "nominative" for w in words[i:end] for r in w.as_noun(
        _CALENDAR | {_TIMES})) else None


def _does(word) -> bool:
    return any(r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
               and r.lemma not in _CALENDAR for r in word.readings[:2])


def without_time(text: str) -> tuple[str, str] | None:
    """The line with no time in it, and the time as it was said; ``None`` where none is told."""
    spans = time_spans(text)
    if not spans:
        return None
    rest, end = "", 0
    for start, stop in spans:
        rest, end = rest + text[end:start], stop
    rest = re.sub(r"\s+", " ", rest + text[end:]).strip()
    rest = re.sub(r"\s+([,.;:!?])", r"\1", rest).lstrip(" ,")
    said = " ".join(text[a:b] for a, b in spans)
    if spans[0][0] == len(text) - len(text.lstrip()):
        said = said[:1].lower() + said[1:]
    return rest, said


_ANY_TIME = frozenset({"время", "пора", "число"})
# what a told time is to name, asked of by the kind of it
_SORTS = {"месяц": _MONTHS, "день": _DAYS | _MONTHS, "число": _MONTHS}


def asked_time(text: str) -> tuple[str, str] | None:
    """«С какого времени работает завод?», «В каком году родился Пушкин?» ask «когда» and name
    the kind of time wanted: the question without that piece, and the piece."""
    if not text.rstrip().endswith("?"):
        return None
    words = _words(text)
    for i, word in enumerate(words[:-1]):
        if not any(r.lemma == "какой" for r in word.readings) or not (
                words[i + 1].as_noun(_CALENDAR | _ANY_TIME)):
            continue
        start = i - 1 if i and _SPELLED.get(words[i - 1].low, words[i - 1].low) in _WITH else i
        rest = (text[:words[start].start] + text[words[i + 1].end:]).strip()
        return re.sub(r"\s+", " ", rest), text[words[start].start:words[i + 1].end].casefold()
    return None


def of_the_kind(asked: str, told: str) -> bool:
    """Whether a told time is of the kind a question wants («до какого числа» — «до 5 мая»)."""
    wanted, said = _words(asked), _words(told)
    first = _SPELLED.get(wanted[0].low, wanted[0].low)
    if first in {"с", "до", "после", "к", "через"} and (
            _SPELLED.get(said[0].low, said[0].low) != first):
        return False
    kind = next((r.lemma for r in wanted[-1].as_noun(_CALENDAR | _ANY_TIME)), None)
    if kind in {"время", "пора"}:
        return True
    if kind == "год" and any(_YEAR.fullmatch(w.text) for w in said):
        return True
    if kind == "час" and any(_CLOCK.fullmatch(w.text) for w in said):
        return True
    return any(w.as_noun(_SORTS.get(kind, frozenset({kind}))) for w in said)


def told_apart(read):
    """A reader of one doing that is given the line without its time; the thought keeps the time.
    A line that is not read so is not read at all: the time would be taken for a thing."""
    from functools import wraps

    from debilgi.language.structured_utterance import (
        StructuredUtterance,
        analyze_structured_utterance,
    )

    @wraps(read)
    def reader(text, **options):
        from debilgi.config import thought_parts_enabled

        given = text.text if isinstance(text, StructuredUtterance) else text
        apart = without_time(given) if thought_parts_enabled() else None
        if apart is None:
            return read(text, **options)
        structure = text if isinstance(text, StructuredUtterance) else (
            analyze_structured_utterance(text))
        if len(structure.clauses) != 1 or structure.corrections:
            return read(text, **options)
        rest, said = apart
        thought = read(analyze_structured_utterance(rest), **options) if rest else None
        return thought and with_time(thought, said)

    return reader


def with_time(thought, said: str):
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    return replace(thought, dependencies=(*thought.dependencies, SemanticDependency(
        TIME, ConceptArgument(ConceptLexeme(said.casefold(), said, "clause")))))
