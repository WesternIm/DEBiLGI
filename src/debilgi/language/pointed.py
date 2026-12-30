"""Where it was told: a line not understood whole can still be shown (``DEBILGI_THOUGHT_LOOSE``).

A question to a long text is mostly about one place in it, and the rare words of the question stand
there: words everyone says all the time tell nothing, a word hardly ever said tells almost by
itself. How rare a word is comes from the talk the book of forms was counted on, and from the text
itself. A word counts in any of its forms, and one grown from the same root counts for less. What
stands in the line before counts for half, for the line may speak of it by «он» or not at all.
A word asked for may be told by another one («умер» — «скончался»): which go for which was counted
over questions of people and the lines that answered them (``books/said_for.ru.json``).

Nothing is claimed to be understood here: the place is found, or none is clear.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:-[^\W\d_]+)*")
_ROOT = 5  # so many letters shared from the start, and most of the word, make one root
_KIN = 0.6
_BEFORE = 0.5
_OTHER, _PLAIN = 0.8, 6.0  # another word tells less, all it can when it goes for this one plainly
COVER, LEAD = 0.4, 0.2  # on texts others wrote questions to: right about 14 times of 15
MAYBE_COVER, MAYBE_LEAD = 0.3, 0.1  # and so five times of six
LONG = 7
_MOST = 24  # so many of the sentences told are looked through closely


@lru_cache(maxsize=65536)
def _lemma(word: str) -> tuple[str, bool]:
    """(its main form, whether it is a word with a thing of its own to say)"""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    r = DEFAULT_MORPHOLOGY.best(word)
    if r is None or not r.corrected_form and not DEFAULT_MORPHOLOGY.knows(word):
        return word, len(word) > 1  # (a new word: which forms are its own, ``_may_be`` tells)
    small = r.part_of_speech in {"pronoun", "preposition", "conjunction", "particle",
                                 "interjection"} or any(
        g in r.grammemes for g in ("Apro", "PRED", "NPRO", "Ques"))
    return r.lemma, not small


def words_of(line: str) -> list[str]:
    """What a line speaks of, each word in its main form."""
    joined = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}(?!\d))", "", line.casefold())
    return [lemma for word in _WORD.findall(joined)
            for lemma, tells in [_lemma(word)] if tells]


def _rare(word: str, lines: Sequence[Counter]) -> float:
    """How much a word tells of the place: by how seldom people say it, and how few of the
    lines here have it."""
    from debilgi.language.heard_forms import heard

    book = heard()
    said = book.said.get(word, 0) if book is not None else 0
    of = max(book.lines, 1) if book is not None else 1
    here = sum(word in line for line in lines)
    return min(math.log((of + 1) / (said + 0.5)), 12.0) / 12.0 + math.log(
        (len(lines) + 1) / (here + 0.5)) / math.log(len(lines) + 2)


def _in_it(word: str, line: Counter) -> float:
    if word in line:
        return 1.0
    # («лявы 33», «Сколько лявов?»: a new word in another form)
    if (may := set(_may_be(word))) and any(may & set(_may_be(other)) for other in line):
        return 1.0
    if len(word) < _ROOT or word[0].isdigit():
        return 0.0
    for other in line:
        same = 0
        for a, b in zip(word, other, strict=False):
            if a != b:
                break
            same += 1
        if same >= _ROOT and same >= 0.6 * max(len(word), len(other)):
            return _KIN
    return 0.0


def starts_of(question: str) -> set[str]:
    """How the words of a question begin, as far as letters tell a word in all its forms."""
    return {w[:max(4, len(w) * 3 // 5)] for w in _WORD.findall(question.casefold())
            if len(w) > 3 or w[0].isdigit()}


def rarest(starts: set[str], texts: Sequence[str]) -> list[float]:
    """How much of these each text has; what few texts have weighs more."""
    low = [text.casefold() for text in texts]
    there = {start: sum(start in text for text in low) for start in starts}
    return [sum(1 / there[start] for start in starts if start in text) for text in low]


def at_hand(question: str, texts: Sequence[str]) -> list[int]:
    """Which turns of a long talk are held in mind for a question, in their order: the last ones,
    and of all the others those that have the most of its words. The others stay where they are
    and come to mind when they are asked about."""
    if len(texts) <= 2 * _MOST:
        return list(range(len(texts)))
    earlier = rarest(starts_of(question), texts[:-_MOST])
    best = sorted(range(len(earlier)), key=lambda i: (-earlier[i], -i))[:_MOST]
    return [*sorted(i for i in best if earlier[i]), *range(len(texts) - _MOST, len(texts))]


def lines_of(texts: Sequence[str], question: str) -> list[str]:
    """What was told, sentence by sentence. Of a long talk, those lines that have most of the
    question by their letters, however long ago they were told, in the order they were told."""
    from debilgi.language.unread_parts import sentences_of

    lines = [one for text in texts for one in sentences_of(text) if one and "?" not in one]
    if len(lines) <= _MOST:
        return lines
    worth = rarest(starts_of(question), lines)
    # (a line goes with the one before it, for it may speak of the same by «он»)
    chosen: set[int] = set()
    for at in sorted(range(len(lines)), key=lambda i: (-worth[i], -i)):
        if len(chosen) >= _MOST:
            break
        chosen |= {at, max(0, at - 1)}
    return [lines[i] for i in sorted(chosen)]


@lru_cache(maxsize=1)
def _goes_for() -> dict[str, dict[str, float]]:
    """A word of a text → the words it is asked for by, and how much oftener than others."""
    from debilgi.language.distributional import ready_book

    try:
        return json.loads(ready_book("said_for.ru.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def _told_of(word: str, line: Counter) -> float:
    """The word stands in the line, or one that goes for it."""
    return _in_it(word, line) or _OTHER * max(
        (min(1.0, ways[word] / _PLAIN) for x in line if word in (ways := _goes_for().get(x, {}))),
        default=0.0)


def marks(question: str, lines: Sequence[str], least: int = 2) -> list[float]:
    """How much of the question stands in each line; empty when it is in none, or names fewer than
    ``least`` things."""
    asked = list(dict.fromkeys(words_of(question)))
    told = [Counter(words_of(line)) for line in lines]
    if len(asked) < least or not told:
        return []
    worth = {word: _rare(word, told) for word in asked}
    if not (whole := sum(worth.values())):
        return []
    found = []
    for at, line in enumerate(told):
        before = told[at - 1] if at else Counter()
        found.append(sum(worth[word] * max(_told_of(word, line), _BEFORE * _in_it(word, before))
                         for word in asked) / whole)
    top = max(range(len(found)), key=found.__getitem__)
    return found if any(_told_of(word, told[top]) for word in asked) else []


def best(question: str, lines: Sequence[str]) -> tuple[int, float, float] | None:
    """(which line, how much of the question stands in it, how far ahead of the next one)."""
    if not (found := marks(question, lines)):
        return None
    at = max(range(len(found)), key=found.__getitem__)
    return at, found[at], found[at] - max((m for i, m in enumerate(found) if i != at), default=0.0)


def perhaps(question: str, texts: Sequence[str]) -> tuple[str, bool] | None:
    """(the sentence the question is about, whether that is clear or only likely)."""
    lines = lines_of(texts, question)
    found = best(question, lines)
    if found is None or found[1] < MAYBE_COVER or found[2] < MAYBE_LEAD:
        return None
    line, clear = lines[found[0]], found[1] >= COVER and found[2] >= LEAD
    # a short one said all it says; in a long one what is asked may be said in other words
    whole, long = understood(line), len(words_of(line)) >= LONG
    if whole and not (clear and long) or not clear and not long:
        return None
    return line, clear and not whole


_NUMBER = r"\d+(?:[ \u00a0]\d{3}(?!\d))*(?:[.,]\d+)?"
_AMOUNT = re.compile(rf"(?<![\w.,]){_NUMBER}(?:\s?[—–-]\s?{_NUMBER})?%?(?![\w%])")
_SPOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_BESIDE = 3  # so many words may stand between an amount and what it is of


def _rows(line: str) -> list[tuple[str, str, frozenset[str]]]:
    """«У Оли 5, у Кати 56»: things of one kind each with its number, as (the part, its number,
    the words of it alone). The row itself shows on which side the number stands."""
    # (what comes before a colon is the head of the row and none of it)
    parts = [p.strip(" .!") for p in re.split(r"[,;]\s+|:\s+|\n|\s+и\s+|\s[—–-]\s(?!\s*\d)", line)]
    told = [(p, m) for p in parts if len(m := list(_AMOUNT.finditer(p))) == 1]
    ends = [(bool(_SPOKEN.search(p[:m[0].start()])), bool(_SPOKEN.search(p[m[0].end():])))
            for p, m in told]
    for side in (0, 1):  # (its name is before the number in each, or else after it in each)
        if len(told) > 1 and all(e[side] for e in ends):
            of = [{_lemma(w.casefold())[0] for w in _SPOKEN.findall(
                p[m[0].end():] if side else p[:m[0].start()])} for p, m in told]
            own = [ws - set.union(*(of[:n] + of[n + 1:])) for n, ws in enumerate(of)]
            if all(own):
                return [(p, m[0].group(), frozenset(ws))
                        for (p, m), ws in zip(told, own, strict=True)]
    return []


def _may_be(word: str) -> tuple[str, ...]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.own_talk import may_be_of

    return () if DEFAULT_MORPHOLOGY.knows(word) else (word, *may_be_of(word))


def _of_the_row(question: str, line: str) -> tuple[bool, str | None]:
    """(whether the line is such a row and the question names one of it, what is told of that)."""
    rows = _rows(line)
    asked = {lemma for w in _SPOKEN.findall(question.casefold()) for lemma, tells in [_lemma(w)]
             if tells and not _does(w)}
    # («лявы 33», «Сколько лявов?»: a new word is known by what both may be forms of)
    may = {m for w in _SPOKEN.findall(question.casefold()) for m in _may_be(w)}
    named = [(p, n) for p, n, own in rows if own & asked or may and any(
        may & set(_may_be(w)) for w in own)]
    if not named:
        return False, None
    there = Counter(words_of(line))
    if len(named) > 1 or any(not _in_it(w, there) and w not in may for w in words_of(question)
                             if w in asked and w != "сколько"):
        return True, None
    part, number = named[0]
    after = part[part.index(number):]  # («Сколько рублей стоит чашка?»: «200 рублей»)
    return True, after if after != number and set(words_of(after)) & asked else part


def piece(question: str, line: str) -> str | None:
    """What of the found place was asked for, where the question tells what kind of thing it is:
    how many of something, or when."""
    from debilgi.language.time_spans import asked_time, of_the_kind, time_spans

    low = question.casefold()
    if (when := asked_time(question)) or re.match(r"(?:[а-яё]+\s+)?когда\b", low):
        spans = [line[a:b].strip(" ,") for a, b in time_spans(line)]
        fit = [s for s in spans if not when or of_the_kind(when[1], s)]
        if len(set(map(str.casefold, fit))) != 1:
            return None
        # (another number there may be a year as well: «(1288)», «1970-х годах»)
        rest = line.replace(fit[0], " ")
        return None if re.search(r"(?<!\d)\d{4}(?!\d)|\d+-[а-я]", rest) or re.search(
            rf"{re.escape(fit[0])}-\w", line) or re.search(r"(?i)\bлет$", fit[0]) else fit[0]
    if (many := re.search(r"\bскольк\w*\s+(.+)", low)) is None:
        from debilgi.language import asked_form

        return not asked_form.undergone(question, line) and _name(
            question, line) or asked_form.told(question, line)
    is_row, told_there = _of_the_row(question, line)
    if is_row:
        return told_there
    of = []  # («Сколько стран содержат …?»: what is counted ends where the doing begins)
    for word in _WORD.findall(many[1]):
        lemma, tells = _lemma(word)
        if len(of) == 3 or _does(word):
            break
        of += [lemma] if tells else []
    asked = set(words_of(question))
    amounts = []
    for m in _AMOUNT.finditer(line):
        # (what a number is of stands before the next one: «390 миллиардов деревьев 16 000 видов»)
        # («со 415 000 до 587 000 километров»: both are of the same)
        rest = re.sub(rf"^(\s*[^\W\d_]{{1,3}}\s+){_NUMBER}", r"\1", line[m.end():])
        after = _SPOKEN.findall(re.split(r"[(;:.\d]|^\s*,", rest)[0])[:_BESIDE + 1]
        told = [_lemma(w.casefold())[0] for w in after]
        amounts.append((m.group(), after, told))
    amounts += [(w, _SPOKEN.findall(line[m.end():])[:_BESIDE + 1], [
        _lemma(o.casefold())[0] for o in _SPOKEN.findall(line[m.end():])[:_BESIDE + 1]])
        for m in _SPOKEN.finditer(line) for w in [m.group()] if _counts(w)]
    fit = [(n, after, told) for n, after, told in amounts if of and of[0] in told]
    if len(fit) > 1:
        # («Сколько километров занимает бассейн?»: the number of the part that tells of that)
        near = by_the_part(question, line, [line.index(n) for n, *_ in fit], [
            w for w in of if all(w in told for *_, told in fit)])
        fit = fit if near is None else [fit[near]]
    if len(fit) != 1 or n_in(fit[0][0], question):
        return None
    number, after, told = fit[0]
    upto = told.index(next(w for w in reversed(of) if w in told and w in asked)) + 1
    before = re.search(r"([^\W\d_]+)\s+$", line[:line.index(number)])
    place = before is not None and not question.casefold().startswith(
        before[1].casefold()) and _lemma_part(before[1]) == "preposition"
    return " ".join((*((before[1].casefold(),) if place else ()), number, *after[:upto]))


def _led(text: str) -> set[tuple[str, str]]:
    """«вместо ножей»: a word with what leads it in."""
    words = _SPOKEN.findall(text.casefold())
    return {(a, _lemma(b)[0]) for a, b in itertools.pairwise(words)
            if _lemma_part(a) == "preposition"}


def by_the_part(question: str, line: str, places: Sequence[int], besides=(),
                of_all: bool = False) -> int | None:
    """Which of the places stands in the part of the line that says most of the question;
    ``of_all``: and no other part says more."""
    asked = Counter(w for w in words_of(question) if w not in besides)
    # (what is in brackets is said by the way, and parts nothing)
    plain = re.sub(r"\([^()]*\)", lambda m: " " * len(m[0]), line)
    cuts = [0, *(m.end() for m in re.finditer(r"[,;:]\s|\s[—–-]\s", plain)), len(line)]
    parts = {(a, b): sum(_in_it(w, asked) > 0 for w in set(words_of(plain[a:b])))
             for a, b in itertools.pairwise(cuts)}
    told = [next(n for (a, b), n in parts.items() if a <= at < b) if plain[at].strip() else -1
            for at in places]
    best = max(told)
    if of_all:
        if best < max(parts.values()):
            return None
        # («… вместо ножей?»: how it was done is told in another part, so is what was asked for)
        a, b = next(p for p in parts if p[0] <= places[told.index(best)] < p[1])
        how = _led(question) & _led(plain)
        if not how <= _led(plain[a:b]):
            return None
    return told.index(best) if best > 0 and told.count(best) == 1 else None


_CAPITAL = re.compile(r"(?:(?<![^\W\d_])[А-ЯЁA-Z][\w’'-]*\.?)(?:\s+(?:де|фон|ван|да|ди|дю|аль|the|of)?\s*"
                      r"[А-ЯЁA-Z][\w’'-]*\.?)*")


def _name(question: str, line: str) -> str | None:
    """«Кто …?», «В каком городе …?»: the one name in the place the question has not said."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    low = question.casefold()
    who = re.match(r"(?:\w+\s+)?(?:кто|кого|кому|кем)\b", low)
    where = re.match(r"(?:где|куда|откуда|(?:в|из|на)\s+как\w+\s+\w+)\b", low)
    if not who and not where:
        return None
    asked = set(words_of(question))
    found = {}
    for m in _CAPITAL.finditer(line):
        words = [w for w in _SPOKEN.findall(m.group())]
        first = not line[:m.start()].strip(' "«—-(')
        if not words:
            continue
        reads = [DEFAULT_MORPHOLOGY.best(w.casefold()) for w in words]
        grams = [set(r.grammemes) if r is not None else set() for r in reads]
        if len(words) == 1 and not grams[0] & {"Name", "Surn", "Patr", "Geox", "Orgn"} and (
                first or reads[0] is not None and reads[0].is_known):
            continue  # («в Битве», and how any line begins)
        lemmas = {_lemma(w.casefold())[0] for w in words}
        if lemmas & asked or any(_in_it(x, Counter(asked)) for x in lemmas):
            continue
        place = any("Geox" in g for g in grams)
        man = any(g & {"Name", "Surn", "Patr"} for g in grams) and not place
        before = re.search(r"(?i)(?<!\w)(в|во|из|на|под|около|возле|у)\s+$", line[:m.start()])
        if who and (place or before and before[1].casefold() in {"в", "во", "на"}) or (
                where and (man or not before)):
            continue
        said, end = m.group(), m.end()
        while said[-1] != "." and reads[-1] is not None and (
                reads[-1].part_of_speech == "adjective") and (
                more := re.match(r"\s+([^\W\d_]+)", line[end:])):
            # («в Каракитайское ханство»: the name goes on in small letters)
            said, end = said + more.group(), end + more.end()
            reads.append(DEFAULT_MORPHOLOGY.best(more[1].casefold()))
        found[frozenset(lemmas)] = (f"{before[1].casefold()} " if where else "") + (
            said if len(words[-1]) < 3 else said.rstrip("."))
    return next(iter(found.values())) if len(found) == 1 else None


def _lemma_part(word: str) -> str | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return r.part_of_speech if (r := DEFAULT_MORPHOLOGY.best(word.casefold())) else None


def _does(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    r = DEFAULT_MORPHOLOGY.best(word)
    return r is not None and bool({"VERB", "PRTS", "INFN"} & set(r.grammemes))


def n_in(number: str, question: str) -> bool:
    return number in question


@lru_cache(maxsize=8192)
def _counts(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    r = DEFAULT_MORPHOLOGY.best(word.casefold())
    return r is not None and "NUMR" in r.grammemes


def understood(line: str) -> bool:
    """Whether every word with something to say has its place in what was read."""
    from debilgi.language import new_words
    from debilgi.language.own_talk import UNCHANGING, new_names, taking
    from debilgi.language.run_together import _words_in
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.soundness import sound

    # (a new word is one word more, and what is told of it is understood as well)
    words = new_words.meant(line, lambda one: read_thoughts(
        one, perspective="user", freely=False))
    with taking({w: UNCHANGING + w.capitalize() for w in new_names(line)} | words):
        thoughts = sound(read_thoughts(line, perspective="user"), line)
    if not thoughts or any(d.role == "unread" for t in thoughts for d in t.dependencies):
        return False
    held = set(_words_in(thoughts))
    held |= {lemma for word in held for lemma in words_of(word)}
    may = {m for word in held for m in _may_be(word)}
    return all(word in held or may & set(_may_be(word)) for word in words_of(line))


__all__ = ["at_hand", "best", "by_the_part", "lines_of", "marks", "perhaps", "understood", "words_of"]
