"""A long sentence of a book taken apart, and only what tells something whole is kept.

«Эти циклоны небольшие и часто возникают у полюса; кожура у семян жёлтая» holds several things
said one after another. Each is read alone, by the very same measure as a short sentence is; the
rest is left. A cut is only made where what stands before it is told for itself: before «и», «а»,
«но» with a doing after it, at a semicolon, and at what is added of a thing that is not the one the
sentence is about («выбирает поток, который готов»). What is added of the one it is about narrows
it («Поток, который готов, получает…» is not said of every thread), so there nothing is cut. Nor is
a sentence that sets a condition, or says «only» or «not», taken apart at all.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought
from debilgi.language.unread_parts import sentences_of

THROUGH = "through"  # (evidence: a piece put into the line was left aside)
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_BOUND = frozenset({"если", "чтобы", "только", "лишь", "либо", "ли", "хотя", "кроме", "пока",
                    "когда", "ни", "нельзя", "якобы", "будто", "или", "как", "чем", "что"})
_ALSO = re.compile(r"\s*,?\s+(?:и|а|но|поэтому)\s+|\s*;\s*")
_ADDED = re.compile(r",\s+(?=[^\W_])")
_EACH = frozenset({"любой", "каждый", "весь", "все", "всякий", "никакой", "тот", "такой"})
_DOES = frozenset({"verb", "predicate"})


def taken_apart(sentence: str, understood: Callable[[str], tuple[ClauseThought, ...]]
                ) -> tuple[ClauseThought, ...]:
    """What the parts of a sentence tell, where it is not understood whole."""
    words = [w.casefold() for w in _WORD.findall(sentence)]
    if set(words) & _BOUND or words[:1] == ["не"] or re.search(r"\([^)]*;", sentence):
        return ()
    return _told(sentence.strip().rstrip(".! "), understood, 3)


def through(sentence: str, understood: Callable[[str], tuple[ClauseThought, ...]]
            ) -> tuple[ClauseThought, ...]:
    """«Кит, самое большое животное, живёт в море»: what is told around something put in, with
    the put-in piece left aside. It has to be a piece that only tells more of the word before it:
    the same one named again, or what it is like. One that sets a condition, denies something or
    gives another's opinion is no such piece, and then nothing is taken."""
    said = sentence.strip().rstrip(".! ")
    marks = [m for m in re.finditer(r"\s*(?:,(?!\d)|\(|\)|\s[–—-](?=\s))\s*", said)]
    for size in range(1, min(4, len(marks))):  # (the piece may have commas of its own)
        for i in range(len(marks) - size):
            before, piece = said[:marks[i].start()], said[marks[i].end():marks[i + size].start()]
            after = said[marks[i + size].end():]
            if ("(" in marks[i][0]) != (")" in marks[i + size][0]) or not after:
                continue
            kind = "said_by_the_way" if "(" in marks[i][0] else _of_the_last(before, piece)
            if kind == "same" and _goes_on_listing(piece, after):
                continue  # («Россия, Германия, Голландия и Франция»)
            if kind is None or _turns(piece):
                continue
            if told := understood(_sentence(f"{before} {after}")):
                narrow = kind == "which" and not _WORD.findall(before)[-1][:1].isupper()
                return tuple(replace(t, evidence=(*t.evidence, *(("guess",) if narrow else ()),
                                                  THROUGH)) for t in told)
    return ()


def _of_the_last(before: str, piece: str) -> str | None:
    """How a piece goes with the word it follows: «which» it is, or the «same» named again."""
    last, first = _WORD.findall(before), _WORD.findall(piece)
    if not last or not first:
        return None
    of = [r for r in DEFAULT_MORPHOLOGY.parse_word(last[-1].casefold())
          if r.part_of_speech in {"noun", "pronoun"} and r.case]
    if not of:
        return None
    if _reads(first[1] if len(first) > 1 and _reads(first[0]) is not None and _reads(
            first[0]).part_of_speech == "preposition" else first[0]) is not None and any(
            w for w in first[:2] if (r := _reads(w)) is not None and r.lemma == "который"):
        return "which"
    if any(r.part_of_speech == "participle" and r.case and any(
            r.case == o.case and r.number == o.number for o in of)
            for r in DEFAULT_MORPHOLOGY.parse_word(first[0].casefold())):
        return "which"
    if _does(piece):
        return None
    named = next((w for w in first if (r := _reads(w)) is not None and r.part_of_speech == "noun"),
                 None)
    if named is None or any((r := _reads(w)) is not None and r.part_of_speech in {
            "conjunction", "preposition"} for w in first[:first.index(named)]):
        return None
    cases = {(r.case, r.number) for r in DEFAULT_MORPHOLOGY.parse_word(named.casefold())
             if r.part_of_speech == "noun"}
    return "same" if cases & {(o.case, o.number) for o in of} else None


def _goes_on_listing(piece: str, after: str) -> bool:
    words = _WORD.findall(after)
    then = _reads(words[0]) if words else None
    return then is None or then.part_of_speech in {"conjunction", "noun", "adjective"} or any(
        (r := _reads(w)) is not None and r.part_of_speech == "conjunction"
        for w in _WORD.findall(piece)[:1])


def _turns(piece: str) -> bool:
    return bool({w.casefold() for w in _WORD.findall(piece)} & {"если", "якобы", "будто"})


def of_a_line(text: str, understood: Callable[[str], tuple[ClauseThought, ...]]
              ) -> tuple[ClauseThought, ...]:
    """What each sentence of a turn tells, where the turn is not understood as it stands: a
    sentence that is understood tells it by itself, a long one by its parts."""
    if "?" in text:
        return ()
    told = []
    sentences = sentences_of(text)
    for sentence in sentences:
        told += (understood(sentence) if len(sentences) > 1 else ()) or through(
            sentence, understood) or taken_apart(sentence, understood)
    return tuple(told)


def _told(said: str, understood, deeper: int) -> tuple[ClauseThought, ...]:
    if told := understood(_sentence(said)):
        return told
    if not deeper:
        return ()
    for cut in _ALSO.finditer(said):
        before, after = said[:cut.start()], said[cut.end():]
        if ";" not in cut[0] and not _does(after):
            continue  # («кошек и собак»: two things, and one thing said)
        first = _told(before, understood, deeper - 1)
        if not first:
            continue
        about = _about(before, first[0])
        rest = _told(after, understood, deeper - 1) if _names_itself(after) else ()
        if not rest and about and ";" not in cut[0]:
            rest = _told(f"{about} {after}", understood, deeper - 1)
        return (*first, *rest)
    for cut in _ADDED.finditer(said):
        before, after = said[:cut.start()], said[cut.end():]
        if not _adds(after) or not _WORD.findall(before):
            continue
        # («Кит, который …, ест рыбу»: what stands inside narrows the one it is about)
        first = understood(_sentence(before))
        if first and not _narrows(before, first):
            return first
    return ()


def _sentence(said: str) -> str:
    said = said.strip()
    return f"{said[:1].upper()}{said[1:]}."


def _reads(word: str):
    return DEFAULT_MORPHOLOGY.best(word.casefold())


def _does(said: str) -> bool:
    return any((r := _reads(w)) is not None and (
        r.part_of_speech in _DOES or "ADJS" in r.grammemes or "PRTS" in r.grammemes)
        for w in _WORD.findall(said))


def _names_itself(said: str) -> bool:
    """Whether what follows has someone of its own to tell of before its doing."""
    for word in _WORD.findall(said):
        read = _reads(word)
        if read is None:
            continue
        if read.part_of_speech in _DOES:
            return False
        if read.part_of_speech == "noun" and any(
                r.case == "nominative" for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())):
            return True
    return False


def _adds(said: str) -> bool:
    """«который готов», «созданный в 1990 году»: more of the thing named last."""
    read = _reads(_WORD.findall(said)[0])
    return read is not None and (read.lemma == "который" or read.part_of_speech == "participle")


def _narrows(before: str, told: tuple[ClauseThought, ...]) -> bool:
    """Whether what is added after ``before`` may be of the one it is about, or of each such."""
    words = [w.casefold() for w in _WORD.findall(before)]
    if any((r := _reads(w)) is not None and r.lemma in _EACH for w in words):
        return True
    return any(words[-1] in {w.casefold() for x in (
        d.argument.head, *d.argument.postmodifiers) for w in _WORD.findall(x.surface)}
        for t in told for d in t.dependencies if d.role == "subject")


def _about(before: str, told: ClauseThought) -> str:
    """The words that name the one a part is about, where it opens with them."""
    who = next((d.argument for d in told.dependencies if d.role == "subject"), None)
    if who is None:
        return ""
    names = {w.casefold() for x in (who.head, *who.modifiers, *who.postmodifiers)
             for w in _WORD.findall(x.surface)}
    end = 0
    for word in _WORD.finditer(before):
        if word[0].casefold() not in names:
            break
        end = word.end()
    opened = before[:end]
    return opened if names <= {w.casefold() for w in _WORD.findall(opened)} else ""
