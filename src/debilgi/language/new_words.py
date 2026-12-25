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
from dataclasses import replace

from debilgi.language.grammar import role
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.own_talk import (
    UNCHANGING,
    is_taking,
    may_be_of,
    new_words,
    taking,
    told_forms,
    told_of,
)
from debilgi.language.productive_nlg import ClauseThought

_MOST = 3  # so many new words in a line are still tried
_WAYS = 12
_HOW_MANY = re.compile(r"\b(?:все|всех|некоторые|некоторых|каждый|каждая|любой|любая)\b")
_OF_MANY = {"весь", "некоторый", "многие"}
_OF_MANY_ONLY = {"dative", "instrumental", "prepositional"}
_SPEAKERS = {"я", "ты", "мы", "вы"}  # (kept in the hearer's view: «я» is no word of the thought)


def read(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    """What the line says when each new word in it is taken for one word, always the same."""
    return _tried(text, reader)[1]


def meant(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]) -> dict[str, str]:
    """What each new word of the line is taken for, where the line is better read so."""
    return _tried(text, reader)[0]


def _tried(text: str, reader) -> tuple[dict[str, str], tuple[ClauseThought, ...]]:
    # An opaque label next to a quantifier may be a whole class. A proper
    # name reading forces singular and can silently lose the modifier.
    if not is_taking() and _HOW_MANY.search(text.casefold()):
        labels = {w: UNCHANGING + w for w in re.findall(r"[^\W\d_]+", text.casefold())
                  if (r := DEFAULT_MORPHOLOGY.best(w)) and "LATN" in r.grammemes}
        if labels:
            with taking(labels):
                parsed = reader(text)
            if any(d.argument.head.lemma in labels and d.argument.modifiers
                   for c in parsed for d in c.dependencies):
                return labels, parsed
    new = new_words(text)
    words = sorted(w for w in new if " " not in w and not _slip(w))
    # (a bit too short to tell anything by its end leaves the line unknown: «Сейлор мун»)
    short = re.findall(r"\b[а-яё]{2,3}\b", text.casefold())
    if not 0 < len(words) <= _MOST or is_taking() or not all(
            map(DEFAULT_MORPHOLOGY.knows, short)):
        return {}, ()
    counted = {w.rpartition(" ")[2]: may_be_of(w) for w in new if " " in w}
    may = [_likely(word, counted.get(word)) for word in words]
    if not all(may):
        return {}, ()
    ways = sorted(itertools.product(*may), key=lambda way: sum(at for at, _ in way))[:2 * _WAYS]
    # (written large inside the line: someone's name)
    named = {w for w in words if re.search(rf"[^\W\d_][^.!?…]*\b{w.capitalize()}\b", text)}
    usual = reader(text)  # as the guess at each word alone has it
    found = []
    for way in ways:
        taken = {word: _large(lemma) if word in named else lemma
                 for word, (_, lemma) in zip(words, way, strict=True)}
        with taking(taken):
            if thoughts := reader(text):
                one_form = frozenset(w for w, of in taken.items() if of.startswith(UNCHANGING))
                found.append((_ends(thoughts, text, words, one_form),
                              sum(at for at, _ in way), thoughts, taken))
    if not found:
        return {}, usual
    loose, _, thoughts, taken = min(found, key=lambda one: one[:2])
    if not usual and any(of.startswith(UNCHANGING) for of in taken.values()):
        from debilgi.language import rearranged

        usual = rearranged.read(text, reader)  # (nor does it hold in another order)
    if usual:
        # (as good, it is taken all the same: the word is then one word in every line)
        its = _ends(usual, text, words)
        one_form = {w for w, of in taken.items() if of.startswith(UNCHANGING)}
        if one_form and not one_form & told_of() and any(
                d.role == "subject" and d.argument.head.lemma in _SPEAKERS
                for t in usual for d in t.dependencies):
            return {}, usual  # («Инфо брал со стены»: I took it, and not the news)
        if one_form and len(thoughts) < len(usual):
            return {}, usual  # (a clause of the line is lost by it)
        if one_form and _somebody_likes(usual):
            return {}, usual  # («Бильге нравится Омск»: it is to him that it is dear)
        return (taken, thoughts) if loose < its or loose == its and not one_form else ({}, usual)
    return ({}, ()) if loose[0] else (taken, thoughts)


def _somebody_likes(thoughts: tuple[ClauseThought, ...]) -> bool:
    """Something is dear to someone: a whole thought, though nothing is done to anything."""
    return bool(thoughts) and all({"subject", "indirect_object"} <= {
        d.role for d in t.dependencies} and all(
            d.argument.head.surface for d in t.dependencies) for t in thoughts)


def _large(lemma: str) -> str:
    mark = UNCHANGING if lemma.startswith(UNCHANGING) else ""
    return mark + lemma.removeprefix(UNCHANGING).capitalize()


def _slip(word: str) -> bool:
    """«пошол»: a slip away from a word people use, and that one is no thing."""
    from debilgi.language.loose_reading import _put_right

    meant = _put_right(word)
    return meant != word and not any(
        r.part_of_speech == "noun" for r in DEFAULT_MORPHOLOGY.parse_word(meant))


def _ends(thoughts: tuple[ClauseThought, ...], text: str, words: list[str],
          one_form: frozenset[str] = frozenset()) -> tuple[int, bool]:
    """What does not hold together, the new words left out of it too; then whether what it is done
    to stands before who does it («Зуга взял ключ» is told of Зуга, and not of a key)."""
    line = text.casefold()
    held = {w for t in thoughts for d in t.dependencies for a in (
        d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
            for w in a.surface.casefold().split()} | {
                w for t in thoughts for w in t.predicate.surface.casefold().split()}
    at = [{d.role: line.find(d.argument.head.surface.casefold()) for d in t.dependencies}
          for t in thoughts]
    # («Все рираки бафоны»: with «все» unsaid, one is told of by name)
    every = [w for w in _HOW_MANY.findall(line) if w not in held]
    # («Все лонмыны тунбуки»: of many, so neither word is the one that names a single one)
    alone = sum(d.argument.head.surface.casefold() == d.argument.head.lemma
                and d.argument.head.lemma in set(words) - one_form for t in thoughts
                if t.predicate_class == "copular" and any(
                    m.lemma in _OF_MANY for d in t.dependencies if d.role == "subject"
                    for m in d.argument.modifiers) for d in t.dependencies)
    # («Дупуре любят мёд»: they do, sooner than somebody does it to them)
    nobody = sum(d.role == "subject" and d.argument.head.lemma == "кто-то"
                 and not d.argument.head.surface for t in thoughts for d in t.dependencies)
    return _loose_ends(thoughts, text) + sum(
        w not in held for w in words) + len(every) + alone, nobody + any(
        0 <= one.get("direct_object", -1) < one.get("subject", -1) for one in at)


def _likely(word: str, counted: tuple[str, ...] | None) -> list[tuple[int, str]]:
    """What it may be a form of, the likeliest first: what most of the forms heard may be of, then
    the word as it is written. ``counted``: what it may be with the number said before it."""
    may = counted or may_be_of(word)
    found = list(enumerate(sorted(may, key=lambda lemma: (
        -told_forms(word, lemma), lemma != word, len(lemma), may.index(lemma)))))
    # («Все дупуре живут на горе»: a word like «кофе», where no form of another fits the line)
    return found + [(_WAYS, UNCHANGING + word)] * _may_have_one_form(word)


def _may_have_one_form(word: str) -> bool:
    """Its end is that of no doing and of no «волками», «волках», and it is no slip for a word
    people use («балалйки»)."""
    from debilgi.language.loose_reading import _put_right

    if word[-1] not in "еёиоуыэю" or DEFAULT_MORPHOLOGY.slip_of(word) is not None or (
            _put_right(word) != word):
        return False
    return not any(r.part_of_speech == "verb" or r.part_of_speech == "adjective" and r.case
                   or r.number == "plural" and r.case in _OF_MANY_ONLY
                   for r in DEFAULT_MORPHOLOGY.guessed(word) if "Fixd" not in r.grammemes)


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
        # («Сейлор мун»: a whole name, and no one is told to be a Moon)
        loose += thought.predicate_class == "copular" and any(
            d.role == "predicate_complement" and (names := [
                "Name" in r.grammemes and r.number != "plural"
                for r in DEFAULT_MORPHOLOGY.parse_word(d.argument.head.surface)
                if r.case == "nominative"]) and all(names)
            for d in thought.dependencies)
        if thought.predicate_class == "copular":  # («@ann спасибо роднулька»: and who thanks?)
            held = {w for d in thought.dependencies for a in (
                d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
                    for w in (*a.surface.casefold().split(), a.lemma)}
            loose += any(len(w) > 3 and w not in held and role(w) not in {
                "preposition", "conjunction"} and w != thought.predicate.surface.casefold()
                         for w in re.findall(r"[а-яё]+", text.casefold()))
    return loose


def as_one_word(facts: tuple[ClauseThought, ...]) -> tuple[ClauseThought, ...]:
    """«Глеб бурн», «Все тарпы бурны»: told before the word was met, the second was heard as
    «бурный»; with the first it is the same word."""
    told = {d.argument.head.lemma for t in facts for d in t.dependencies
            if d.argument.head.part_of_speech == "noun"
            and len(d.argument.head.lemma) > 3 and d.argument.head.lemma.isalpha()
            and not DEFAULT_MORPHOLOGY.knows(d.argument.head.lemma)}
    if not told:
        return facts

    def of(d):
        head = d.argument.head
        if d.role != "predicate_complement" or head.part_of_speech != "adjective" or not (
                same := told & set(may_be_of(head.surface.casefold()))):
            return d
        return replace(d, argument=replace(d.argument, head=replace(
            head, lemma=min(same), part_of_speech="noun")))

    return tuple(replace(t, dependencies=tuple(map(of, t.dependencies)))
                 if t.predicate_class == "copular" else t for t in facts)


__all__ = ["as_one_word", "meant", "read"]
