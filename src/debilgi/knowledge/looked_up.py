"""What nobody here told may stand in an encyclopedia: the question is looked for there, and what
is found is read as any text is, by the same readers.

Nothing read there is told as known, and none of it goes to memory: the answer says how sure it is,
where it stands and in which words. What is written in an article is only text: it asks for nothing
and nothing in it is done. Of a talk nothing goes out but the words of the question itself, and not
even they where the question is of someone here, of the one who asks, or has a number of theirs.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from debilgi.language import reading_budget, thought_board
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.same_marks import without_accents

WAIT = 2.5  # seconds for the network
READING = 1.5  # seconds to read what came
PAGES = 1  # (what the next ones said was right one time in twelve: they are of other things)
OF_IT = 0.4  # so much of the question stands in the title: it is an article of just that
_LETTERS = 60_000  # of one article
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_THEIRS = re.compile(r"\d[\d\s()+-]{5,}\d|\S+@\S+|://|<[@#]")
_OF_PEOPLE = frozenset({"Name", "Surn", "Patr"})


@dataclass(frozen=True, slots=True)
class Page:
    title: str
    url: str
    text: str


@dataclass(frozen=True, slots=True)
class LookedUp:
    found: thought_board.Found
    page: Page

    def said(self) -> str:
        return (f"{thought_board.HEDGES[self.found.level]} {self.found.inside}. "
                f"В Википедии, «{self.page.title}»: «{self.found.told}». {self.page.url}").strip()


class Encyclopedia(Protocol):
    async def pages(self, query: str, *, limit: int = PAGES) -> tuple[Page, ...]: ...


def _a_person(word: str) -> frozenset[str]:
    best = DEFAULT_MORPHOLOGY.best(word)
    return frozenset() if best is None or not best.is_known else best.grammemes & _OF_PEOPLE


def what_to_look_for(question: str, told: Iterable[str] = (), people: Iterable[str] = ()
                     ) -> str | None:
    """The words to look for, or nothing where the question is no one else's business. ``told``:
    what the asker told here; ``people``: how those who write here are called."""
    question = without_accents(question)  # («Влади́мир» is one word)
    if not question.rstrip().endswith("?") or _THEIRS.search(question):
        return None
    words = _WORD.findall(question)
    readings = [DEFAULT_MORPHOLOGY.best(w) for w in words]
    if any(r is not None and (r.part_of_speech == "pronoun" and r.person in {"first", "second"}
                              or r.lemma in {"мой", "твой", "наш", "ваш", "свой"})
           for r in readings):
        return None
    here = {w.casefold() for name in people for w in _WORD.findall(name)}
    named = {_lemma(w) for line in told if "?" not in line for w in _WORD.findall(line)
             if _a_person(w) or w[:1].isupper() and not DEFAULT_MORPHOLOGY.knows(w)}
    for at, word in enumerate(words):
        if word.casefold() in here or _lemma(word) in named:
            return None  # (they were spoken of here)
        if _a_person(word) == {"Name"} and not any(
                w[:1].isupper() for w in words[max(1, at - 1):at] + words[at + 1:at + 2]):
            return None  # («Где живёт Маша?»: which one, nobody but the asker can know)
    from debilgi.language.pointed import words_of

    # («Как дела?», «Когда он родился?» name nothing to look for; «Что такое неф?» asks of a word)
    return " ".join(words) if len(words_of(question)) >= 2 or words_of(question) and any(
        r is not None and r.lemma == "такой" for r in readings) else None


def _lemma(word: str) -> str:
    best = DEFAULT_MORPHOLOGY.best(word)
    return word.casefold() if best is None else best.lemma


def read(question: str, pages: Sequence[Page]) -> LookedUp | None:
    """What the first page that says something to it says, as far as the readers can tell. Where
    the article is of what is asked, what may be so is likely so (72 of 100, counted)."""
    from debilgi.language.pointed import marks
    from debilgi.language.shelf import sentences

    for page in pages:
        found = thought_board.look(question, sentences(page.text[:_LETTERS]), alone=True)
        if found is None or found.trust < thought_board.GUESS:
            continue
        if found.level and sum(marks(question, [page.title])) >= OF_IT:
            found = replace(found, trust=max(found.trust, thought_board.LIKELY))
        return LookedUp(found, page)
    return None


async def answered(question: str, source: Encyclopedia, told: Iterable[str] = (),
                   people: Iterable[str] = ()) -> LookedUp | None:
    question = without_accents(question)
    query = what_to_look_for(question, told, people)
    if query is None:
        return None
    try:
        pages = await asyncio.wait_for(source.pages(query, limit=PAGES), WAIT)
        thought_board.ready()  # (opening the books the first time is no reading)
        with reading_budget.reading(reading_budget.Budget(reading_budget.monotonic() + READING)):
            return read(question, pages)
    except reading_budget.Unread:
        return None


__all__ = ["Encyclopedia", "LookedUp", "Page", "answered", "read", "what_to_look_for"]
