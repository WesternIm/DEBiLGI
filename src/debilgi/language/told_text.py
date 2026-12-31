"""A text told by someone about others («Волк съел мел. Вернулся к двери и постучал»), read
sentence by sentence and told again.

In a talk a doing with no one named («купил хлеб») is the speaker's own. In a told text it is of
the one told of last whose form fits, and is «я» or «ты» only where the text says so."""

import collections
import json
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.spoken import talk, whole

_QUOTED = re.compile(r"«[^»]*»?")
_ONES = {"я": r"(?i)\b(?:я|мы)\b", "ты": r"(?i)\b(?:ты|вы)\b"}
_BACK = 6  # (how many of those told of are kept in mind)


@dataclass(frozen=True)
class Told:
    line: str
    thoughts: tuple
    ties: tuple = ()  # (which thought, which other, the words that tie the first to the other)


def _fits(who, verb: dict) -> bool:
    of = dict(who.head.features)
    if who.preposition or verb.get("number") != of.get("number", verb.get("number")):
        return False
    if verb.get("tense") == "past" and verb.get("number") == "singular":
        return bool(of.get("gender")) and of["gender"] == verb.get("gender")
    return verb.get("person") in {None, "third"}


def _most_likely(those, often):
    """Whom a doing with no one named is of: one named late, and one who does much here. (On 649
    named doers hidden in plain texts it is right in 66 of 100, and the last named in 59.)"""
    return max(enumerate(those), default=(0, None), key=lambda one: (
        math.log(1 + often[one[1].head.lemma]) + one[0] / 2))[1]


def read(text: str, sentences=None) -> tuple[Told, ...]:
    from debilgi.language import shelf
    from debilgi.language.semantic_graph import read_thoughts

    guessed: frozenset = frozenset()
    if sentences is None:
        text, guessed = talk(text)
    seen: list = []
    often: collections.Counter = collections.Counter()  # (the one a tale is about does most in it)
    told: list[Told] = []
    for line in whole(sentences if sentences is not None else shelf.sentences(text)):
        said = _QUOTED.sub("", line)
        here = []
        for thought in read_thoughts(line, guessed=True):
            subject = next((d for d in thought.dependencies if d.role == "subject"), None)
            if subject is None:
                here.append(thought)
                continue
            who = subject.argument
            verb = dict(thought.predicate.features)
            if who.head.lemma in _ONES and not re.search(_ONES[who.head.lemma], said) and (
                    verb.get("tense") == "past" or verb.get("person") == "third"):
                last = _most_likely([one for one in seen if _fits(one, verb)], often)
                if last is None:
                    here.append(thought)
                    continue
                thought = replace(thought, evidence=(*thought.evidence, "same_doer"),
                                  dependencies=tuple(
                    replace(d, argument=last) if d is subject else d
                    for d in thought.dependencies))
            elif who.head.lemma not in _ONES and who.head.part_of_speech in {
                    "noun", "proper_noun", "pronoun"}:
                seen = [*(s for s in seen if s.head.lemma != who.head.lemma), who][-_BACK:]
                often[who.head.lemma] += 1
            here.append(thought)
        if line in guessed:
            here = [replace(t, evidence=(*t.evidence, "guess")) for t in here]
        told.append(Told(line, tuple(here), ties(line, here)))
    return tuple(told)


_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_TIES = frozenset({"conjunction", "particle", "adverb", "preposition", "pronoun"})
_BESIDE = frozenset({"и", "а", "но", "да", "или", "же", "то", "вот", "что"})


def small_word(word: str) -> bool:
    best = DEFAULT_MORPHOLOGY.best(word)
    return best is not None and best.part_of_speech in _TIES and not best.person or word == "того"


@lru_cache(maxsize=1)
def _meanings() -> dict:
    path = Path(__file__).resolve().parents[3] / "books" / "ties.ru.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def answers(words: str) -> str | None:
    """Which question the clause after these words answers («потому что» — «почему»), as people's
    questions have shown (``scripts/offline/learnt/ties.py``); ``None`` where they have not."""
    found = _meanings().get(words)  # (the whole of them: «так что» is no «так как»)
    return found[0] if found else None


def ties(line: str, thoughts) -> tuple:
    """How the doings of one sentence hang together: the small words a clause opens with that
    belong to nothing said in it («…, потому что», «Когда …, »), kept as they stand. What they
    mean is not decided here."""
    low = _QUOTED.sub(lambda m: " " * len(m[0]), line).casefold()
    places = sorted((found.start(), at) for at, t in enumerate(thoughts) if (
        found := re.search(rf"\b{re.escape(t.predicate.surface.casefold())}\b", low)))
    held = []
    for order, (place, at) in enumerate(places):
        begin = max(low.rfind(mark, 0, place) for mark in ",;:—") + 1
        if order and begin <= places[order - 1][0]:
            continue  # (one clause with the doing before it)
        own = {w for d in thoughts[at].dependencies for a in (d.argument,) for piece in (
            a.head, *a.modifiers, *a.postmodifiers) for w in piece.surface.casefold().split()}
        opens = []
        start = begin
        if not order and "," not in low[begin:places[1][0] if len(places) > 1 else None]:
            continue
        before = low[:max(begin - 1, 0)]
        lead = re.search(r"\bпотому$|\b[^\W\d_]+ (?:того|тем)$", before)  # «потому, что»
        if lead:
            opens, start = lead[0].split(), begin
        for word in _WORD.finditer(low, start, place):
            best = DEFAULT_MORPHOLOGY.best(word[0])
            if opens and opens[-1] in {"после", "до"} and word[0] == "того":
                opens.append(word[0])
                continue
            if best is None or best.part_of_speech not in _TIES or best.person or (
                    word[0] in own and best.part_of_speech != "conjunction"):
                break
            opens.append(word[0])
        while opens and opens[0] in _BESIDE and len(opens) > 1:
            opens.pop(0)
        if not opens or set(opens) <= _BESIDE:
            continue
        other = places[order - 1][1] if order else places[1][1] if len(places) > 1 else None
        if other is not None:
            held.append((at, other, " ".join(opens)))
    return tuple(held)


def again(told, *, unsure: str = "Кажется, ") -> list[str]:
    """What was understood of each sentence, in his own words; what was not is owned up to."""
    from debilgi.language.productive_nlg import realize_thought

    lines = []
    for one in told:
        each: dict[int, str] = {}
        for at, thought in enumerate(one.thoughts):
            left = [d.argument.head.surface for d in thought.dependencies if d.role == "unread"]
            tied = {w for i, _, words in one.ties if i == at for w in words.split()}
            left = [piece for piece in left if not {*piece.casefold().split()} <= tied]
            bare = replace(thought, dependencies=tuple(
                d for d in thought.dependencies if d.role != "unread"), evidence=tuple(
                e for e in thought.evidence if e not in {"guess", "loose"}))
            if not (found := realize_thought(bare)):
                continue
            words = re.sub(r"(?<![.!?…])»$", "».", found[0].text)
            if "guess" in thought.evidence and unsure:
                words = f"{unsure}{words[:1].lower()}{words[1:]}"
            words += f" [не понял: {'; '.join(left)}]" if left else ""
            if words not in each.values():
                each[at] = words
        for at, other, words in one.ties:
            if unsure and any(each.get(i, "").startswith(unsure) for i in (at, other)):
                continue  # (what one is not sure of is not built on)
            if at in each and other in each and at != other:
                each[other] = joined(each.pop(at), words, each[other], one.line)
        lines.append(" ".join(each.values()) or "[не понял]")
    return lines


def joined(tied: str, words: str, other: str, line: str) -> str:
    """«Она плакала, потому что мячик упал.»: the two said as one, in the order they stood in."""
    def small(text: str) -> str:
        first = text.split(maxsplit=1)[0] if text else ""
        name = first and re.search(rf"[^.!?…«\s]\s+{re.escape(first)}\b", line)
        return text if name else text[:1].lower() + text[1:]

    if line.casefold().lstrip("«— ").startswith(words.split()[0]):
        return f"{words[:1].upper()}{words[1:]} {small(tied).rstrip(' .')}, {small(other)}"
    return f"{other.rstrip(' .')}, {words} {small(tied)}"


def to_come(words: str) -> frozenset:
    """The doings someone's words speak of as still to be done: «я тебя съем», «спрячь меня».
    (In 160 folk tales such a doing is told of as done after the words twice as often as before
    them: 34 and 17 of 100 for one's own, 20 and 8 for what is asked.)"""
    found = set()
    for word in _WORD.findall(words):
        best = DEFAULT_MORPHOLOGY.best(word.casefold())
        if best is not None and best.part_of_speech == "verb" and (
                best.mood == "imperative" or best.tense == "future" and best.person == "first"):
            found.add(best.lemma)
    return frozenset(found)


def foretold(told) -> list[tuple]:
    """Which doing was spoken of before it was done: its sentence and place, and the sentence and
    place of the words. The nearest words count; whether they were its cause is a guess."""
    held: dict[str, tuple] = {}
    links = []
    for line, one in enumerate(told):
        for at, thought in enumerate(one.thoughts):
            features = dict(thought.predicate.features)
            lemma = thought.predicate.lemma
            speaks = any(
                d.argument.head.part_of_speech == "speech" for d in thought.dependencies)
            if lemma in held and not (speaks or thought.negated) and (
                    features.get("tense") == "past"):
                links.append((line, at, *held.pop(lemma)))
            for dependency in thought.dependencies:
                if dependency.argument.head.part_of_speech == "speech":
                    for doing in to_come(dependency.argument.head.surface):
                        held[doing] = (line, at)
    return links
