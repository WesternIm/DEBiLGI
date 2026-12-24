"""A deed told of as a thing: «Бегать полезно», «Курить это вредно», «Тяжело ли рано вставать?»
(``DEBILGI_THOUGHT_LOOSE``).

What is done stands where a thing would («Бег полезен»), so it is held as one, in the words it was
said with. Which word says what it is like is told by its form and by whether it is said so of a
thing as well; no list of them is kept.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

DEED = "deed"
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_THING = "Дело"  # any thing of the middle gender: what is said of it is said of a deed as well


def _reads(word: str):
    return DEFAULT_MORPHOLOGY.parse_word(word.casefold())


def _infinitive(word: str) -> bool:
    return any("INFN" in r.grammemes for r in _reads(word)[:1])


def _state(word: str) -> str | None:
    """The word a thing is said to be like by («вредно» → «вредный»)."""
    if any(r.part_of_speech in {"verb", "pronoun", "noun"} for r in _reads(word)[:1]):
        return None
    return next((r.lemma for r in _reads(word) if "ADJS" in r.grammemes and (
        r.gender == "neuter")), None)


def read(line: str, understood: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    asks = line.rstrip().endswith("?")
    if re.search(r"[,;:()\n]", line) or re.search(r"[.!?]\s*\S", line):
        return ()
    words = [w for w in _WORD.findall(line)]
    if not 2 <= len(words) <= 10 or any(w.casefold() == "не" for w in words):
        return ()
    small = [w.casefold() for w in words]
    states = [i for i, w in enumerate(words) if _state(w)]
    # («Тяжело рано вставать»: «рано» may be said of a thing too, and here it goes with the deed)
    found = [told for at in states if (told := _read(words, small, at, asks, understood))]
    return found[0] if len(found) == 1 else ()


def _for_whom(words, at: int, deed: int | None) -> list[int]:
    """«|Детям| вредно курить», «Вредно |мне| курить»."""
    return [i for i, w in enumerate(words) if (deed is None or i < deed) and abs(i - at) == 1 and (
        r := _reads(w)[:1]) and r[0].part_of_speech in {"pronoun", "noun"} and any(
            x.case == "dative" for x in _reads(w))]


def _read(words, small, at: int, asks: bool, understood) -> tuple[ClauseThought, ...]:
    said = understood(f"{_THING} {small[at]}.")
    like = next((d for t in said if len(said) == 1 for d in t.dependencies
                 if d.role == "predicate_complement"), None)
    if like is None:
        return ()
    deed = next((i for i, w in enumerate(words) if _infinitive(w)), None)
    rest = [i for i in range(len(words)) if i != at]
    if asks and small[0] == "что":  # («Что вредно?», «Что вредно делать?»)
        rest = [i for i in rest if i and small[i] != "делать"]
        what = ConceptArgument(ConceptLexeme("что", "что", "pronoun"))
    elif deed is not None:
        # the deed with all that goes with it stands on one side of the word
        rest = _for_whom(words, at, deed)
        side = [i for i in range(len(words)) if i != at and i not in rest and small[i] not in {
            "это", "ли", "очень"}]
        if any((i < at) != (deed < at) for i in side):
            return ()
        phrase = " ".join(small[i] for i in side)
        if not understood(f"Оля хочет {phrase}."):
            return ()
        what = ConceptArgument(ConceptLexeme(
            phrase, phrase, "verb", (("mood", "infinitive"), ("gender", "neuter"),
                                     ("number", "singular"))))
    elif "это" in small and small.index("это") == at - 1 and at == len(words) - 1:
        # («Дача это хорошо»: a thing said to be like that)
        told = understood(" ".join(words[:at - 1]) + " это вещь.")
        thing = next((d.argument for t in told if len(told) == 1 for d in t.dependencies
                      if d.role == "subject"), None)
        if thing is None:
            return ()
        what, rest = thing, []
    else:
        return ()
    for_whom = ()
    if rest:  # («Мне вредно курить»)
        helped = understood(f"Оля помогла {' '.join(words[i] for i in rest)}.")
        whom = [d for t in helped if len(helped) == 1 for d in t.dependencies
                if d.role not in {"subject"}]
        if len(whom) != 1 or whom[0].role != "indirect_object":
            return ()
        for_whom = (whom[0],)
    return (replace(
        said[0], dependencies=(SemanticDependency("subject", what), like, *for_whom),
        clause_kind="question" if asks else "statement",
        focus_role="subject" if what.head.lemma == "что" else None,
        evidence=(*said[0].evidence, DEED)),)
