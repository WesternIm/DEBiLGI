"""Being asked with no question in the line (``DEBILGI_THOUGHT_ASKING``).

«Укажи столицу Кубы.», «Летучие мыши относятся к», «Прибор, который измеряет давление:»,
«Вычисли 12*3-6», and the same with things to choose from under it. None of it is a question in
form, and no list says which words ask. An agent that has nothing but words can do one thing about
what it is asked to do: say it. So a request is a question where the thing named in it is one
something can be said of: a question held in it, signs to be worked out, or a description that
fits just one thing told. «Купи хлеб» names bread, and there is nothing to say.

A line with no end is asked by its open place: the told line that says the same and one thing more
has the answer in that one thing. This needs no thought to have been made of the told line, only
that every word of what is asked stands in it in the same form; so what is said then is the told
line itself, word for word.

Which words only join what is told to what it is told of («является», «называется») and which
words ask is seen in a lesson of small cases (``DEBILGI_ASKING_LESSON``): they are what is left
over when what is asked and the answer are taken away.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.grammar import role
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.unread_parts import sentences_of

ENV_LESSON = "DEBILGI_ASKING_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
NOTHING = "-"
_WORD = re.compile(r"[^\W_]+(?:[-–][^\W_]+)*|[-–—](?=\s)")
_DASH = frozenset("-–—")
_SIGNS = r"[\d\s.,()+*/:×·÷^−–-]"
_EXPRESSION = re.compile(rf"(?<![\w.,])(\(?\s*[−-]?\d{_SIGNS}*[\d)])\s*[.!]?\s*$")
_WORKED = re.compile(r"[\d)]\s*[+*/:×·÷^−–-]\s*[(\d]")
_LONE_MINUS = re.compile(r"\d+\s*[-–−]\s*\d+")
_DOER = "doer"
_OF_THEM = frozenset({"все", "некоторые", "ни", "каждый", "каждая", "только", "многие"})
_POINTS = frozenset({"этот", "тот", "такой"})
_NAMED = frozenset({"nominative", "accusative"})
_SAY = frozenset({"noun", "numeral", "number"})
_LATIN, _RUSSIAN = "ABCDEFGH", "АБВГДЕЖЗ"
_SAME_LOOK = str.maketrans("АВСЕН", "ABCEH")
_MARK = re.compile(r"(?:(?<=\s)|^|(?<=[?:;,.]))\(?([A-Za-zА-Яа-я]|\d)\s?[).]\s*(?=\S)")


@dataclass(frozen=True)
class Option:
    mark: str  # as it was written: «В)»
    text: str


@dataclass(frozen=True)
class Told:
    """A told line that has the answer in it, and which part of it that is."""

    line: str
    answer: str


@dataclass(frozen=True)
class Asked:
    """What a line asks, with no question in it or with things to choose from."""

    line: str                        # what is asked, without the options
    question: str | None = None      # the same as a question
    before: str = ""                 # what the turn told before asking
    options: tuple[Option, ...] = ()
    told: Told | None = None
    open: bool = False               # it is seen by its form that something is asked
    each: tuple[str, ...] = ()       # each option put into the open place, as a question


@dataclass(frozen=True)
class Lesson:
    joins: frozenset[str] = frozenset()  # words that only join what is told to what it is of
    asks: frozenset[str] = frozenset()   # words that ask
    never: frozenset[str] = frozenset()  # words of requests to do something


# --- words ---------------------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _readings(word: str) -> tuple:
    return DEFAULT_MORPHOLOGY.parse_word(word)


def _plain(word: str) -> str:
    return word.casefold().replace("ё", "е")


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _lemma(word: str) -> str:
    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return _plain(word) if best is None else _plain(best.lemma)


def _is(word: str, *parts: str) -> bool:
    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return best is not None and best.part_of_speech in parts


def _question_word(word: str) -> bool:
    return "question" in {role(word.casefold()), role(_lemma(word))}


def _opens(word: str) -> bool:
    """A word that begins a clause of its own: one that asks, or points back («который»)."""
    if _question_word(word):
        return True
    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return best is not None and {"Apro", "Anph", "Subx"} <= best.grammemes and (
        best.part_of_speech == "adjective" and best.lemma not in _POINTS)


def _finite(word: str) -> bool:
    best = DEFAULT_MORPHOLOGY.best(word.casefold())
    return best is not None and best.part_of_speech == "verb" and best.mood is not None


def _same(asked: str, told: str, loose: frozenset[str]) -> bool:
    """The same word in the same form; ``loose``: or the same thing named, and the told one may
    stand in any of these cases («столицу Кубы», «самой быстрой птицей является»), or the same
    doing of a doer not named yet («кто открыл?», «открыла Мария»)."""
    if _plain(asked) == _plain(told):
        return True
    if _DOER in loose:
        return any(a.lemma == t.lemma and a.mood is not None and (a.tense, a.mood) == (
            t.tense, t.mood) for a in _readings(asked.casefold())[:1]
            for t in _readings(told.casefold())[:1])
    return bool(loose) and any(
        a.lemma == t.lemma and a.number == t.number and a.case in _NAMED and t.case in loose
        for a in _readings(asked.casefold()) for t in _readings(told.casefold()))


# --- the lesson ----------------------------------------------------------------------------------


def lesson() -> Lesson | None:
    path = lesson_path()
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "asking.txt"


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    joins, asks, never = set(), set(), set()
    anything = frozenset({"nominative", "accusative", "instrumental"})
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") != 2:
            continue
        told, asked, answer = (part.strip() for part in line.split("|"))
        if answer == NOTHING:
            never |= {_lemma(w) for w in _words(asked) if _is(w, "verb")}
            continue
        wanted, given = _words(asked), _words(told)
        left = [w for w in given if not any(_same(a, w, anything) for a in wanted)
                and _plain(w) not in {_plain(a) for a in _words(answer)}]
        joins |= {_lemma(w) for w in left if not w.isdigit()}
        # what joins may be said in the question as well («как называется …?»)
        joins |= {_lemma(w) for w in wanted if _finite(w) and not _question_word(w)
                  and any(_plain(w) == _plain(g) for g in given)
                  and not any(_question_word(g) for g in given)}
        asks |= {_lemma(w) for w in wanted if w.isalpha() and not any(
            _same(w, g, anything) for g in given) and w not in _DASH}
    return Lesson(frozenset(joins) - {"", *_DASH}, frozenset(asks), frozenset(never))


# --- what is there to choose from ----------------------------------------------------------------


def options_of(text: str) -> tuple[str, tuple[Option, ...]]:
    """The line and the things under it to choose from: marks that go on one after another."""
    found = list(_MARK.finditer(text))
    for first in range(len(found)):
        run = [found[first]]
        for one in found[first + 1:]:
            if _goes_on(run[-1][1], one[1]):
                run.append(one)
        if len(run) > 1 and _begins(run[0][1]):
            ends = [m.start() for m in run[1:]] + [len(text)]
            options = tuple(Option(m[0].strip(), text[m.end():end].strip(" \n\t;,."))
                            for m, end in zip(run, ends, strict=True))
            if all(o.text for o in options) and (line := text[:run[0].start()].strip()):
                return line, options
    return text, ()


def _begins(mark: str) -> bool:
    return mark.upper() in {"A", "А", "1"}


def _goes_on(mark: str, then: str) -> bool:
    one, two = mark.upper(), then.upper()
    if one.isdigit() or two.isdigit():
        return one.isdigit() and two.isdigit() and int(two) == int(one) + 1
    if mark.isupper() != then.isupper():
        return False
    looks = one.translate(_SAME_LOOK), two.translate(_SAME_LOOK)
    return any(a in row and b in row and row.index(b) == row.index(a) + 1
               for row, (a, b) in ((_LATIN, looks), (_RUSSIAN, (one, two))))


# --- what a line asks ----------------------------------------------------------------------------


def heard(text: str, lines: Iterable[str] = ()) -> Asked | None:
    """What is asked, where the line is no plain question. ``lines``: what the person told here,
    the oldest first."""
    if (known := lesson()) is None or not text.strip():
        return None
    from debilgi.config import thought_loose_enabled

    if thought_loose_enabled():
        from debilgi.language import writing

        text = "\n".join(map(writing.plain, text.split("\n")))
    if _in_numbers(text, lines):
        return Asked(text.strip(), f"{text.strip().rstrip(' .!?')}?", open=True)
    line, options = options_of(text)
    said = [s for s in (part.strip() for piece in line.split("\n") for part in sentences_of(piece))
            if s]
    if not said:
        return None
    *before, last = said
    told = [*(s for one in lines for s in _told_in(one)), *before]
    if not options and (whole := _how_many_of(last, told)) != last:
        return Asked(last, whole, " ".join(before), open=True)
    found = _asked(last, told, known, bool(options))
    if found is None and not options:
        return None
    question, answer, is_open = found or (last if last.endswith("?") else None, None, True)
    if answer is not None and "?" in last and not _who_is_who(_words(last), answer.line):
        answer = None
    if not options and answer is None and question in {None, last}:
        return None  # (a question in form as it stands: nothing is added to it)
    return Asked(last, question, " ".join(before), options, answer, is_open or bool(options),
                 _put_in(last, options, known) if options else ())


def _how_many_of(line: str, told: Sequence[str]) -> str:
    """«Было 120 рублей. … Сколько осталось?»: how many of what was counted."""
    words = _words(line)
    if not line.endswith("?") or len(words) < 2 or words[0].casefold() != "сколько" or not (
            # («Сколько стоит?», «Сколько будет?» ask of something else)
            any(r.part_of_speech == "verb" and r.tense == "past" and r.gender == "neuter"
                for r in _readings(words[1].casefold()))) or _understood(line) or any(
            r.part_of_speech == "noun" and r.case == "accusative" for w in words[1:]
            for r in _readings(w.casefold())[:1]):
        return line
    for one in reversed(told):
        for number, thing in pairwise(_WORD.findall(one)):
            if number.isdigit() and any(r.part_of_speech == "noun" and r.case == "genitive"
                                        for r in _readings(thing.casefold())):
                many = DEFAULT_MORPHOLOGY.inflect(
                    _lemma(thing), case="genitive", number="plural")
                return re.sub(r"(?i)^(\W*сколько)\b", rf"\1 {many}", line) if many else line
    return line


_SIGNS = re.compile(r"[=√∫^*/·<>≤≥]")


def _in_numbers(text: str, lines: Sequence[str]) -> bool:
    """«Решите уравнение 3x = 7»: what is asked can be worked out of numbers."""
    from debilgi.config import thought_shares_enabled

    if "\n" in text or not re.search(r"\d", text) or not thought_shares_enabled():
        return False
    from debilgi.reckoning import holds, like, nearing, shares, shorter

    if shares.answered(text, lines) is not None:
        return True
    # («Решите неравенство x^2 < 5», «Упростите …»: it is asked whichever way it is worked out)
    return _SIGNS.search(text) is not None and any(
        way(text) is not None for way in (
            holds.answered, like.answered, nearing.answered, shorter.answered))


def _asked(last: str, told: Sequence[str], known: Lesson, chosen: bool):
    words = _words(last)
    if not words:
        return None
    if "?" in last and (any(map(_question_word, words)) or not _names_only(words, known)):
        return _plain_question(last, words, told, known)
    if "?" in last and _understood(last):
        # («Глеб младше Бориса?» asks by itself)
        so = _said_so(words, told, known)
        return (last, so, True) if so or chosen else None
    if (bare := _EXPRESSION.fullmatch(last)) and len(re.findall(r"[+*×·÷:]", bare[1])) and (
            _WORKED.search(bare[1])) and not re.fullmatch(r"\d+[:]\d+", bare[1].strip()):
        return f"{bare[1].strip()} = ?", None, True  # (nothing but signs to be worked out)
    rest = _requested(last, words)
    if rest is not None:
        return _request(last, rest, words, told, known, chosen)
    ends = words[-1]
    hanging = _is(ends, "preposition") and bool(re.search(rf"[^\W_»]\s+{ends}[\s.…:–—-]*$", last))
    joined = _lemma(ends) in known.joins
    is_open = chosen or hanging or "?" in last or joined or bool(
        re.search(r"[^\W_»)\"]\s?[:–—-]\s*$", last))
    if joined and not chosen and (
            _lemma(ends) == "быть" or not _is(ends, "verb") or "," in last
            or last.rstrip().endswith((".", "!"))) and (
            _fits(words, told, known) or _goes_further(words, told, known)) is None:
        return None  # («идеальная вещь была» is a whole thing told)
    if last.rstrip().endswith((".", "!")) and not is_open:
        return None
    if _names_only(words, known):
        if "?" in last and (so := _said_so(words, told, known)):
            return last, so, True
        answer = _fits(words, told, known) if len(_content(words, known)) > 1 or is_open else None
        if "?" in last and answer is None and not chosen and not _bare_name(last, words):
            return None  # («Мы точно про один и тот же сериал?» asks something else)
        question = _which(last, words, known)
        return (question, answer, is_open) if answer or is_open else None
    answer = _goes_further(words, told, known)
    if hanging:
        question = _with_what(last, ends)
    else:
        question = f"{last.rstrip(' :–—-')} что?" if is_open else None
    if is_open:
        return question, answer, True
    return (None, answer, False) if answer and _unfinished(words, answer, known) else None


def _understood(line: str) -> bool:
    from debilgi.language.semantic_graph import read_thoughts

    return bool(read_thoughts(line, perspective="user"))


def _told_in(text: str) -> tuple[str, ...]:
    """The sentences of a turn that tell something as so."""
    return tuple(s for s in sentences_of(text) if not s.rstrip().endswith(("?", ":"))
                 and "?" not in s)


def _requested(line: str, words: Sequence[str]) -> str | None:
    """What a request is about: «Укажи |столицу Кубы|»."""
    at = 0
    while at < len(words) and _is(words[at], "interjection", "particle"):
        at += 1
    if at >= len(words):
        return None
    # («определите» is a request as well as «you will define»)
    if not any(r.part_of_speech == "verb" and (r.mood == "imperative" or at == 0 and (
            "INFN" in r.grammemes)) for r in _readings(words[at].casefold())):
        return None
    at += 1
    while at < len(words) and (_is(words[at], "particle", "interjection") or (
            _is(words[at], "pronoun") and not _question_word(words[at])
            and any(r.case == "dative" for r in _readings(words[at].casefold())))):
        at += 1
    if at >= len(words):
        return "" if _EXPRESSION.search(line) else None
    # (the place of the word in the line, whatever marks stand before it)
    seen = 0
    for n, found in enumerate(_WORD.finditer(line)):
        if n == at:
            seen = found.start()
            break
    return line[seen:].strip()


def _request(line, rest, words, told, known: Lesson, chosen: bool):
    signs = _EXPRESSION.search(line)
    if signs and _WORKED.search(signs[1]):
        if re.search(r"[^\w\s.,:;!?»\"—–-]\s*$", line[:signs.start()]):
            return None  # («Найдите производную t^(2/3)»: a tail of a formula is not what is asked)
        verb = next((_lemma(w) for w in words if _is(w, "verb")), "")
        if verb in known.never or _LONE_MINUS.fullmatch(signs[1].strip()) and (
                verb not in known.asks):
            return None  # («Позвони 25-10»)
        return f"{signs[1].strip()} = ?", None, True
    about = _words(rest)
    if not about:
        return None
    if _question_word(about[0]) or len(about) > 1 and _is(about[0], "preposition") and (
            _question_word(about[1])):
        question = rest.rstrip(" .!:") + "?"
        found = _plain_question(question, about, told, known)
        return question, found[1] if found else None, True
    if not _names_only(about, known) or _is(about[0], "verb") or (
            len(_content(about, known)) < 2 and not chosen):
        return None
    answer = _fits(about, told, known)
    asks = {_lemma(w) for w in words[:len(words) - len(about)]} & known.asks
    if answer is None and not chosen and not asks:
        return None
    return _which(rest, about, known), answer, bool(asks) or chosen


def _plain_question(line, words, told, known: Lesson):
    """A question in form, whose answer stands in a told line no thought was made of."""
    from debilgi.language import what_kind

    found = _by_its_words(line, words, told, known)
    kind = what_kind.kind_asked(words)
    if found is None or found[1] is None or kind is None or any(
            _lemma(w) == kind or r.lemma in what_kind.qualities_of(kind)
            for w in _words(found[1].line) for r in _readings(w.casefold())):
        return found
    return found[0], None, found[2]  # («Какого цвета Бернард?»: not that he is a swan)


def _by_its_words(line, words, told, known: Lesson):
    asked = [w for w in words if not _question_word(w)]
    at = next((i for i, w in enumerate(words) if _question_word(w)), None)
    if at is None or not asked:
        return None
    if not any(_finite(w) and _lemma(w) not in known.joins for w in _main(words)):
        plain = [w for w in _content(asked, known) if _lemma(w) not in known.asks]
        answer = _fits(plain, told, known) if plain else None
        if answer and len(plain) == 1 and not _one_of_a_kind(plain[0]) and len(
                _words(answer.answer)) < 2:
            answer = None  # («Кит это зверь» does not say what an animal is)
        if answer is None and at + 2 < len(words) and _is(words[at + 1], "noun"):
            # («Какой город столица Кубы?»: that it is a city goes without saying)
            answer = _fits(words[at + 2:], told, known)
        return line, answer, False
    if at + 1 < len(words) and _is(words[at + 1], "noun") and any(
            r.lemma == _lemma(words[at]) and r.part_of_speech == "adjective"
            for r in _readings(words[at].casefold())):
        # «Какой прибор измеряет давление?»: a thing it was told to be, and what it does
        if answer := _fits(asked, told, known):
            return line, answer, False
    return line, _in_place_of_the_asked(words, at, told, known), False


# --- finding it in what was told -----------------------------------------------------------------


def _content(words: Sequence[str], known: Lesson) -> list[str]:
    return [w for w in words if w not in _DASH and _lemma(w) not in known.joins]


def _main(words: Sequence[str]) -> list[str]:
    """The words up to where a clause of its own begins («напиток | который делают из молока»)."""
    kept = []
    for word in words:
        if kept and _opens(word):
            break
        kept.append(word)
    return kept


def _names_only(words: Sequence[str], known: Lesson) -> bool:
    """A thing named, whatever is said to tell it from others, and nothing told of it."""
    main = _main(words)
    return any(_is(w, "noun") for w in main) and not any(
        _finite(w) and _lemma(w) not in known.joins for w in main) and not (
        _is(main[0], "preposition"))


def _bare_name(line: str, words: Sequence[str]) -> bool:
    """«Столица Кубы?»: nothing but the name of a thing."""
    return "," not in line and len(words) > 1 and all(
        _is(w, "noun", "adjective", "numeral") or not _readings(w.casefold()) for w in words) and (
        not any("Apro" in r.grammemes for w in words for r in _readings(w.casefold())[:1])) and (
        any(r.case == "nominative" for r in _readings(words[0].casefold()))) and not (
        # («Дорога мокрая?» asks what it is like)
        _is(words[-2], "noun") and _is(words[-1], "adjective") and any(
            r.case == "nominative" for r in _readings(words[-1].casefold())))


def _one_of_a_kind(word: str) -> bool:
    return any({"Name", "Surn", "Geox", "Patr"} & r.grammemes for r in _readings(
        word.casefold())[:1]) or word[:1].isupper()


def _speaks_of_us(words: Sequence[str]) -> bool:
    return any(r.person in {"first", "second"} for w in words
               for r in _readings(w.casefold())[:1])


def _left(asked: Sequence[str], told: Sequence[str], loose: frozenset[str]) -> list[int] | None:
    """The places of the told words that nothing asked stands for; ``None``: something asked is
    not told there."""
    free = list(range(len(told)))
    for word in asked:
        at = next((i for i in free if _same(word, told[i], frozenset())), None)
        if at is None:
            at = next((i for i in free if _same(word, told[i], loose)), None)
        if at is None:
            return None
        free.remove(at)
    return free


def _same_whose(asked: Sequence[str], told: Sequence[str], of=_lemma) -> bool:
    """«Длина моста» is told of the same bridge: whose it is stands by the same word."""
    ties = {(of(a), _plain(b)) for a, b in pairwise(told)}
    return all((of(a), _plain(b)) in ties for a, b in pairwise(asked)
               if _is(a, "noun", "adjective", "verb", "preposition") and _is(b, "noun")
               and DEFAULT_MORPHOLOGY.best(b.casefold()).case == "genitive")


def _span(line: str, places: Sequence[int]) -> str:
    found = [m for m in _WORD.finditer(line)]
    return line[found[places[0]].start():found[places[-1]].end()]


def _fits(asked: Sequence[str], told: Iterable[str], known: Lesson) -> Told | None:
    """What a description fits: the told line has all of it on one side, and what it is on the
    other."""
    asked = _content(asked, known)
    if not any(DEFAULT_MORPHOLOGY.knows(w.casefold()) for w in asked):
        return None  # («Переведи u-na-ka-na-si»: not a word of it is known, nor what is asked)
    for line in reversed(list(told)):
        words = _words(line)
        if len(words) <= len(asked) or _speaks_of_us(words):
            continue
        joined = [i for i, w in enumerate(words) if w in _DASH or _lemma(w) in known.joins
                  or i and _opens(w)]
        cases = _NAMED | ({"instrumental"} if any(
            _is(words[i], "verb") for i in joined) else frozenset())
        left = _left(asked, words, frozenset(cases))
        if left is None or not _same_whose(asked, words):
            continue
        left = [i for i in left if i not in joined]
        if not left or left[-1] - left[0] != len(left) - 1 or left[0] and (
                left[-1] != len(words) - 1 and left[0] - 1 not in joined):
            continue
        given = [words[i] for i in left]
        first = next((w for w in given if _is(w, *_SAY) or not _readings(w.casefold())
                      or w[:1].isupper()), None)
        if first is None or any(_finite(w) for w in _main(given)) or "не" in map(
                _plain, words) and "не" not in map(_plain, asked):
            continue
        if not any(r.case in cases or r.case is None for r in _readings(first.casefold())):
            continue  # («столица Кубы без света»)
        if _is(given[0], "preposition", "conjunction"):
            continue
        return Told(line, _span(line, left))
    return None


def _said_so(asked: Sequence[str], told: Iterable[str], known: Lesson) -> Told | None:
    """«Гавана столица Кубы?»: the very same was told."""
    whole = asked
    asked = _content(asked, known)
    return next((Told(line, line) for line in reversed(list(told)) if len(asked) > 1 and _left(
        asked, _content(_words(line), known), frozenset()) == []
        and _same_whose(asked, _words(line), _plain)
        and not _speaks_of_us(_words(line)) and _who_is_who(whole, line)), None)


def _who_is_who(asked: Sequence[str], line: str) -> bool:
    """«Все звери коты?» is not told by «Все коты звери»: of whom it is said counts."""
    if any(map(_question_word, asked)) or not any(w.casefold() in _OF_THEM for w in asked):
        return True
    return [_plain(w) for w in asked if w.isalpha()] == [
        _plain(w) for w in _words(line) if w.isalpha()]


def _goes_further(asked: Sequence[str], told: Iterable[str], known: Lesson,
                  loose: frozenset[str] = frozenset()) -> Told | None:
    """The told line that says the same, word for word, and one thing more."""
    asked = [w for w in asked if w not in _DASH]
    if not any(DEFAULT_MORPHOLOGY.knows(w.casefold()) for w in asked):
        return None  # («Переведи u-na-ka-na-si»: not a word of it is known, nor what is asked)
    for line in reversed(list(told)):
        words = [w for w in _words(line)]
        if len(words) <= len(asked) or _speaks_of_us(words):
            continue
        left = _left(asked, words, loose)
        if left is None or not _same_whose(asked, words):
            continue
        left = [i for i in left if words[i] not in _DASH]
        if not left or left[-1] - left[0] != len(left) - 1 or ("не" in map(_plain, words)) != (
                "не" in map(_plain, asked)):
            continue
        if _is(asked[-1], "preposition") and not (
                left[0] and _plain(words[left[0] - 1]) == _plain(asked[-1])):
            continue
        return Told(line, _span(line, left))
    return None


def _in_place_of_the_asked(words, at: int, told, known: Lesson) -> Told | None:
    """«Кто перевёл балладу на русский?»: the told line with a name where the question word is."""
    asked = [w for i, w in enumerate(words) if i != at]
    who = any(r.case == "nominative" for r in _readings(words[at].casefold()))
    found = _goes_further(asked, told, known, frozenset({_DOER}) if who else frozenset())
    if found is None:
        return None
    given = _words(found.answer)
    cases = {r.case for r in _readings(words[at].casefold()) if r.case}
    if not cases and "Apro" not in {g for r in _readings(words[at].casefold())
                                    for g in r.grammemes} and not _tells(words[at], given):
        return None  # («Рома спит в комнате» does not say when)
    named = next((w for w in given if _is(w, *_SAY) or w[:1].isupper()), None)
    if named is None:
        return None
    has = {r.case for r in _readings(named.casefold()) if r.case}
    if cases and has and not cases & has:
        return None
    if at and _is(words[at - 1], "preposition") != _is(given[0], "preposition") and _is(
            given[0], "preposition"):
        return None
    if _plain(words[at]) in {"кто", "что"} and _is(given[0], "preposition"):
        return None
    return found


def _tells(asked: str, given: Sequence[str]) -> bool:
    """Whether what is told is of the kind that «где» or «когда» asks for: a time or a place."""
    from debilgi.language.time_spans import tells_time

    when = any(tells_time(w.casefold()) for w in given)
    if asked.casefold() == "когда":
        return when
    return asked.casefold() in {"где", "куда", "откуда"} and not when and (
        _is(given[0], "preposition", "adverb"))


def _unfinished(words: Sequence[str], answer: Told, known: Lesson) -> bool:
    """With nothing in the line to show that something is asked: what is missing is what such a
    doing is not told without (who does it, or what is given to someone)."""
    given = _words(answer.answer)
    if not given or _is(given[0], "preposition", "conjunction", "adverb"):
        return False
    verbs = [i for i, w in enumerate(words) if _finite(w)]
    if not verbs:
        return False
    cases = {r.case for w in given for r in _readings(w.casefold())}
    # («телефон» may be who does it or what is done to)
    doer = any(c == {"nominative"} for i, w in enumerate(words) if i not in verbs
               for c in [{r.case for r in _readings(w.casefold()) if r.case in _NAMED}])
    if "nominative" in cases and not doer:
        return True
    return bool(cases & _NAMED) and any(
        r.case == "dative" for w in words[verbs[0] + 1:] for r in _readings(w.casefold())[:1])


# --- the same as a question ----------------------------------------------------------------------


def _with_what(line: str, preposition: str) -> str | None:
    cases = DEFAULT_MORPHOLOGY.expected_cases(preposition.casefold())
    for case in ("dative", "genitive", "instrumental", "accusative", "prepositional"):
        if case in cases and (form := DEFAULT_MORPHOLOGY.inflect("что", case=case)):
            return f"{line.rstrip(' :–—-')} {form}?"
    return None


def _which(line: str, words: Sequence[str], known: Lesson) -> str | None:
    """«напиток, который делают из молока» → «какой напиток делают из молока?», «столицу Кубы» →
    «какая столица Кубы?»."""
    line = line.rstrip(" .!?:–—-")
    words = list(words)
    while words and (words[-1] in _DASH or _lemma(words[-1]) in known.joins):
        cut = words.pop()
        line = line[:line.rfind(cut)].rstrip(" .!:–—-,")
    head = next((i for i, w in enumerate(words) if _is(w, "noun")), None)
    if head is None or not re.search(r"[а-яё]", words[head].casefold()):
        return None  # («Who ate the fish?»: no words of this language)
    noun = DEFAULT_MORPHOLOGY.best(words[head].casefold())
    if len(words) == 1:
        asks = "кто" if noun.animacy == "animate" else "что такое"
        return f"{asks} {_as_named(words[0], noun)}?"
    named = [_as_named(w, noun) for w in words[:head + 1]]
    asks = DEFAULT_MORPHOLOGY.inflect("какой", case="nominative", **(
        {"number": "plural"} if noun.number == "plural" else {
            "number": "singular", "gender": noun.gender or "masculine"}))
    after = line[line.find(words[head]) + len(words[head]):]
    if told_by := re.match(r"\s*,\s*(\w+)\s+(.*)", after, re.S):
        own = told_by[1].casefold()
        if _opens(own):
            if any(r.case == "nominative" for r in _readings(own)):
                return f"{asks} {' '.join(named)} {told_by[2]}?"
            which = DEFAULT_MORPHOLOGY.best(own)
            if which is not None and which.case:
                turned = [DEFAULT_MORPHOLOGY.inflect(w, case=which.case, **(
                    {"number": noun.number} if noun.number else {})) or w for w in named]
                return f"{_like(own)} {' '.join(turned)} {told_by[2]}?"
    return f"{asks} {' '.join(named)}{after}?"


def _like(which: str) -> str:
    """«который», «которого» → «какой», «какого»: the same place, asked."""
    best = DEFAULT_MORPHOLOGY.best(which)
    features = {k: v for k, v in (("case", best.case), ("number", best.number),
                                  ("gender", best.gender)) if v}
    return DEFAULT_MORPHOLOGY.inflect("какой", **features) or which


def _as_named(word: str, noun) -> str:
    read = next((r for r in _readings(word.casefold()) if r.case in _NAMED
                 and r.part_of_speech != "verb"), None)
    if read is None or read.case == "nominative":
        return word if word[:1].isupper() and word[1:].islower() is False else word.lower()
    features = {"case": "nominative"} | ({"number": read.number} if read.number else {})
    if read.part_of_speech != "noun" and read.number != "plural" and (noun.gender):
        features["gender"] = noun.gender
    return DEFAULT_MORPHOLOGY.inflect(read.lemma, **features) or word


def _put_in(line: str, options: Sequence[Option], known: Lesson) -> tuple[str, ...]:
    """Each thing to choose from in the open place, asked about."""
    words = _words(line)
    at = next((i for i, w in enumerate(words) if _question_word(w)), None) if "?" in line else None
    bare = line.rstrip(" ?.:–—-…")
    if at is None:
        rest = _requested(line, words)
        if rest is not None:
            return ()
        return tuple(f"{bare} {_lowered(o.text)}?" for o in options)
    if at == 0 and len(words) > 1:
        found = [m for m in _WORD.finditer(line)]
        after = line[found[0].end():].strip(" ?")
        return tuple(f"{after} {_lowered(o.text)}?" for o in options)
    return ()


def _lowered(text: str) -> str:
    first = _WORD.match(text)
    if first and _is(first[0], "noun", "adjective") and not any(
            {"Name", "Surn", "Geox"} & set(r.grammemes)
            for r in _readings(first[0].casefold())[:1]):
        return text[:1].lower() + text[1:]
    return text


# --- choosing ------------------------------------------------------------------------------------


def chosen(asked: Asked, answer: str) -> Option | None:
    """The one thing to choose from that an answer names, and what was asked does not."""
    given, own = [_lemma(w) for w in _words(answer)], {_lemma(w) for w in _words(asked.line)}

    def named(option: Option) -> int:
        words = [_lemma(w) for w in _words(option.text)]
        fits = words and any(given[i:i + len(words)] == words
                             for i in range(len(given) - len(words) + 1))
        return len(words) if fits and not set(words) <= own else 0

    by = sorted(asked.options, key=named, reverse=True)
    if not by or not named(by[0]) or len(by) > 1 and named(by[1]) == named(by[0]):
        # (a name may be told in full and offered in part, or the other way round)
        near = [o for o in asked.options if (words := {_lemma(w) for w in _words(o.text)} - own)
                and (words <= set(given) or set(given) - own <= words and set(given) - own)]
        return near[0] if len(near) == 1 else None
    return by[0]

