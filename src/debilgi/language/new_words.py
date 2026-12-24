"""A line about things nobody has a word for yet (``DEBILGI_THOUGHT_LOOSE``): «Все манпоки любят
балпыху», «Рулас это манпок».

A new word has no entry in any dictionary, but its end says what it may be a form of: «балпыху» of
«балпыха» or of «балпых». Each of these is tried through the whole line, and the one is taken with
which the line holds together: who does it, what it is done to, no word left over. The forms the
person used before weigh too (``own_talk.lemma_told``). Where two do and say different things, or
where most of the line is new («фепы мируют дрюки»), nothing is taken.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable

from debilgi.language.grammar import role
from debilgi.language.own_talk import (
    is_taking,
    may_be_of,
    new_words,
    taking,
    told_forms,
)
from debilgi.language.productive_nlg import ClauseThought

_MOST = 3  # so many new words in a line are still tried
_WAYS = 12
_SPEAKERS = {"я", "ты", "мы", "вы"}  # (kept in the hearer's view: «я» is no word of the thought)

def read(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    """What the line says when each new word in it is taken for one word, always the same."""
    return _tried(text, reader)[1]


def meant(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]) -> dict[str, str]:
    """What each new word of the line is taken for, where the line is better read so."""
    return _tried(text, reader)[0]


def _tried(text: str, reader) -> tuple[dict[str, str], tuple[ClauseThought, ...]]:
    new = new_words(text)
    words = sorted(w for w in new if " " not in w)
    if not 0 < len(words) <= _MOST or is_taking():
        return {}, ()
    counted = {w.rpartition(" ")[2]: may_be_of(w) for w in new if " " in w}
    may = [_likely(word, counted.get(word)) for word in words]
    if not all(may):
        return {}, ()
    ways = sorted(itertools.product(*may), key=lambda way: sum(at for at, _ in way))[:_WAYS]
    # (written large inside the line: someone's name)
    named = {w for w in words if re.search(rf"[^\W\d_][^.!?…]*\b{w.capitalize()}\b", text)}
    usual = reader(text)  # as the guess at each word alone has it
    found = []
    for way in ways:
        taken = {word: lemma.capitalize() if word in named else lemma
                 for word, (_, lemma) in zip(words, way, strict=True)}
        with taking(taken):
            if thoughts := reader(text):
                found.append((_loose_ends(thoughts, text), sum(at for at, _ in way), thoughts,
                              taken))
    if not found:
        return {}, usual
    loose, _, thoughts, taken = min(found, key=lambda one: one[:2])
    if usual:
        # (as good, it is taken all the same: the word is then one word in every line)
        return (taken, thoughts) if loose <= _loose_ends(usual, text) else ({}, usual)
    return ({}, ()) if loose else (taken, thoughts)

def _likely(word: str, counted: tuple[str, ...] | None) -> list[tuple[int, str]]:
    """What it may be a form of, the likeliest first: what most of the forms heard may be of, then
    the word as it is written. ``counted``: what it may be with the number said before it."""
    may = counted or may_be_of(word)
    return list(enumerate(sorted(may, key=lambda lemma: (
        -told_forms(word, lemma), lemma != word, len(lemma), may.index(lemma)))))

def _loose_ends(thoughts: tuple[ClauseThought, ...], text: str) -> int:
    """How much of the reading does not hold together as well as it might."""
    loose = 0
    for thought in thoughts:
        roles = {d.role for d in thought.dependencies}
        who = [d.argument.head for d in thought.dependencies if d.role == "subject"]
        loose += not (_SPEAKERS & {t.casefold() for t in text.split()}) and (
            not who or who[0].surface.casefold() not in text.casefold())
        loose += any(d.role == "comparison" and not d.argument.preposition and (
            d.argument.grammatical_case or dict(d.argument.head.features).get("case")
        ) != "genitive" for d in thought.dependencies)  # («выше Болгума»: of «Болгум»)
        loose += "indirect_object" in roles and "direct_object" not in roles
        loose += thought.predicate.surface.casefold() not in text.casefold() and (
            thought.predicate_class != "copular")
        if thought.predicate_class == "copular":  # («@ann спасибо роднулька»: and who thanks?)
            held = {w for d in thought.dependencies for a in (
                d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
                    for w in (*a.surface.casefold().split(), a.lemma)}
            loose += any(len(w) > 3 and w not in held and role(w) not in {
                "preposition", "conjunction"} and w != thought.predicate.surface.casefold()
                         for w in re.findall(r"[а-яё]+", text.casefold()))
    return loose

__all__ = ["meant", "read"]
