"""A line that is written wrong, and that anyone would understand (``DEBILGI_THOUGHT_LOOSE``).

«кот рыба съел», «кит жить море», «вася пошол в школу»: the reader asks every sign to agree, so
one wrong ending costs it the whole line. A person weighs the signs: the form of a word, whether
it goes with the doing, whether it is alive, what such a doing is told with, where the word
stands. None of them is a rule here, the order of words neither: how far each can be trusted was
counted on lines read with no doubt (``book.roles.json``, ``scripts/offline/roles_book.py``).

What comes out is a guess and is kept as one («наверное»). Where the signs do not tell who is who
(«волк лиса поймать»), where more than one thing is said, or where the line asks, orders or
supposes, nothing comes out. A line the reader can read never gets here.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_CASES = ("nominative", "genitive", "dative", "accusative", "instrumental", "prepositional")
_STANDS = {"subject": "nominative", "direct_object": "accusative", "indirect_object": "dative"}
_TIES = frozenset({"а", "и", "но", "ну", "да"})
OF = "of"  # whose or of what the thing before it is («ограничение скорости»)
LOOSE = "loose"  # (evidence: read by weighing the signs)
WRONG = 0.2      # how often a sign is written wrong in a line that got here
SURE = 0.85      # who is who is told only where the others together weigh less than the rest
_MOST = 8        # words of a line that says one thing


_EVERY_DAY = 1 / 1000  # once in so many lines
_TOLD_ENOUGH = 6  # so many tellings of a doing show what it is told with


@lru_cache(maxsize=8192)
def _readings(word: str) -> tuple:
    return DEFAULT_MORPHOLOGY.parse_word(word.casefold())


def reads_as(word: str, part: str, lemma: str) -> bool:
    return any(r.part_of_speech == part and r.lemma == lemma for r in _readings(word))


def is_preposition(word: str) -> bool:
    return any(r.part_of_speech == "preposition" for r in _readings(word)[:1])


def thing(word: str, before: str | None = None) -> tuple[str, str] | None:
    """The thing named, and the case it stands in (after ``before``: one that word goes with)."""
    fits = DEFAULT_MORPHOLOGY.expected_cases(before) if before else _CASES
    read = next((r for r in _readings(word) if r.part_of_speech == "noun" and r.case in fits), None)
    return None if read is None else (read.lemma, read.case)


def _nouns(word: str) -> list:
    """The readings of a word as a thing or someone, of the one lemma that is likeliest."""
    found = [r for r in _readings(word) if r.part_of_speech in {"noun", "pronoun"} and r.case]
    return [r for r in found if r.lemma == found[0].lemma] if found else []


def _doing(word: str):
    return next((r for r in _readings(word)[:2] if r.part_of_speech == "verb"
                 and r.mood != "imperative"), None)


def signs_of(words: list[str], at: int, doing: int) -> dict[str, str]:
    """What a word shows of its place in the doing, whatever that place is."""
    reads, verb = _nouns(words[at]), _doing(words[doing])
    if not reads or verb is None:
        return {}
    # (where it stands: which of the things named, and on which side of the doing)
    earlier = sum(bool(_nouns(w)) and not is_preposition(before) for before, w in zip(
        ("", *words), words[:at], strict=False))
    signs = {"form": "|".join(sorted({r.case for r in reads})),
             "alive": reads[0].animacy or "unknown",
             "side": f"{'before' if at < doing else 'after'} {min(earlier, 2)}"}
    if verb.mood is not None and verb.number:
        signs["goes"] = "yes" if any(_goes(r, verb) for r in reads) else "no"
    return signs


def _goes(noun, verb) -> bool:
    return noun.number == verb.number and (
        verb.tense != "past" or verb.number == "plural" or not noun.gender
        or noun.gender == verb.gender) and (
        verb.tense == "past" or (noun.person or "third") == (verb.person or "third"))


# --- the book ------------------------------------------------------------------------------------


def _book() -> dict | None:
    from debilgi.language.distributional import ready_book

    path = ready_book("book.roles.json")
    try:
        return _loaded(str(path), path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
def _loaded(path: str, _changed: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _share(counts: dict[str, int], value: str, all_of: dict[str, int]) -> float:
    """How often such a sign goes with the place, some of the signs being written wrong."""
    among, total = sum(counts.values()), sum(all_of.values())
    anyway = (all_of.get(value, 0) + 0.5) / (total + 1)
    return (1 - WRONG) * (counts.get(value, 0) + anyway) / (among + 1) + WRONG * anyway


def _signs_say(book: dict, role: str | None, signs: dict[str, str]) -> float:
    """How well the signs go with the place; ``None``: with any."""
    told = 0.0
    for name, value in signs.items():
        all_of: dict[str, int] = {}
        for one in book["signs"].values():
            for k, n in one.get(name, {}).items():
                all_of[k] = all_of.get(k, 0) + n
        told += math.log(_share(all_of if role is None else book["signs"].get(role, {}).get(
            name, {}), value, all_of))
    return told


def _told_with(book: dict, doing: str, roles: tuple[str, ...]) -> float:
    """How often such a doing is told with just these places filled."""
    def share(counts: dict[str, int], role: str) -> float:
        total = sum(counts.values())
        return sum(n for k, n in counts.items() if role in k.split("|")) / total if total else 0.0

    every: dict[str, int] = {}
    for counts in book["doings"].values():
        for k, n in counts.items():
            every[k] = every.get(k, 0) + n
    own, told = book["doings"].get(doing, {}), 0.0
    many = sum(own.values())
    takes = {g for r in _readings(doing)[:1] for g in r.grammemes} & {"tran", "intr"}
    for role in ("subject", "direct_object", "indirect_object", "location"):
        usual = share(every, role)
        if role == "direct_object" and takes:
            usual = 0.6 if "tran" in takes else 0.01
        p = (share(own, role) * many + usual * 3) / (many + 3)
        p = min(max(p, 0.005), 0.99)
        told += math.log(p if role in roles else 1 - p)
    return told


# --- the line ------------------------------------------------------------------------------------


_LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


def everyone_says(lemma: str) -> bool:
    """A word of every day, by how often people say it."""
    from debilgi.config import thought_loose_enabled

    if not thought_loose_enabled() or (book := _book()) is None:
        return False
    return book["lemmas"].get(lemma, 0) >= _EVERY_DAY * book["lines"]


def seldom_of_a_thing(doing: str) -> bool:
    """«петь»: people mostly tell who does it, and not what is done to; so «Камни поют» is of the
    stones. («отнимать» is told with what is taken away.)"""
    from debilgi.config import thought_loose_enabled

    if not thought_loose_enabled() or (book := _book()) is None:
        return False
    told = book["doings"].get(doing, {})
    every = sum(told.values())
    return every >= _TOLD_ENOUGH and 3 * sum(
        n for roles, n in told.items() if "direct_object" in roles.split("|")) <= every


def near(word: str):
    """(what was slipped, the word it would be): each word one slip away."""
    for i in range(len(word) + 1):
        here, rest = word[:i], word[i:]
        if rest:
            yield f"{rest[0]}>", here + rest[1:]
            for letter in _LETTERS:
                if letter != rest[0]:
                    yield f"{rest[0]}>{letter}", here + letter + rest[1:]
        if len(rest) > 1 and rest[0] != rest[1]:
            yield f"{rest[:2]}><", here + rest[1] + rest[0] + rest[2:]
        for letter in _LETTERS:
            yield f">{letter}", here + letter + rest


def is_word(word: str) -> bool:
    return any(r.is_known and r.corrected_form is None for r in _readings(word))


@lru_cache(maxsize=4096)
def _put_right(word: str) -> str:
    """A word nobody knows as the one it was meant to be: one that people use, a slip away, by
    a slip that people make («шо» for «шё»: which ones they make was counted as well)."""
    if is_word(word) or len(word) < 4 or (book := _book()) is None:
        return word
    word = word.replace("ё", "е")
    slips, used = book["slips"], book["words"]
    every = sum(slips.values()) or 1
    meant = sorted(((used[w] ** 0.5 * (slips.get(slip, 0) + 0.1) / every, w)
                    for slip, w in set(near(word)) if used.get(w, 0) > 2 and is_word(w)),
                   reverse=True)
    if not meant or len(meant) > 1 and meant[1][1] != meant[0][1] and (
            meant[0][0] < 2 * meant[1][0]):
        return word
    return meant[0][1]


def read(line: str, whole: Callable[[str], tuple]) -> tuple[ClauseThought, ...]:
    if (book := _book()) is None or "?" in line or "," in line:
        return ()
    # (what is written as a name is left as it is written)
    said = [w.group() for w in _WORD.finditer(line)]
    words = [w.casefold() if w[:1].isupper() else _put_right(w) for w in said]
    slips = sum(w != s.casefold().replace("ё", "е") and w != s.casefold()
                for w, s in zip(words, said, strict=True))
    if 2 * slips > len(words):
        return ()  # («фепы мируют дрюки»: words that nobody knows are sooner new than wrong)
    if words and words[0] in _TIES:
        words = words[1:]  # («а кот рыба съел»: it only ties the line to what was said)
    if not 1 < len(words) <= _MOST or any(ch.isdigit() for ch in line):
        return ()
    doings, things, like, left, little, denied = [], [], [], [], {}, False
    for i, word in enumerate(words):
        best = _readings(word)[:1]
        part = best[0].part_of_speech if best else None
        if part == "verb":
            doings.append(i)
        elif part == "preposition":
            little[i + 1] = word
        elif word == "не":
            denied = True
        elif part in {"noun", "pronoun"} and _nouns(word) and best[0].is_known:
            things.append(i)
        elif part == "adjective" and best[0].case and any(
                0 <= j < len(words) and _nouns(words[j]) for j in (i - 1, i + 1)):
            like.append(i)
        elif not is_word(word) or part == "adjective" and "Apro" in best[0].grammemes:
            left.append(i)  # («кароч», «сама»: nothing is known by it of who is who)
        elif part in {"conjunction", "adjective", "participle", "numeral", "number"}:
            return ()  # (more is told than one doing holds)
    if len(doings) != 1 or not 0 < len(things) < 5 or denied:
        return ()
    doing = _doing(words[doings[0]])
    if doing is None or doing.person in {"first", "second"} and not any(
            r.person == doing.person for i in things for r in _nouns(words[i])):
        return ()  # («смотрите афтер-шоу» is no one's doing told of)
    if doing.number == "plural" and _done_by_them(words, things, little, doing):
        return ()  # («Меня зовут Олег», «Они копали»: they do it, whoever they are)
    ranked = sorted(_ways(book, words, doings[0], doing, things, little), reverse=True,
                    key=lambda way: way[0])
    if not ranked:
        return ()
    weights = [math.exp(way[0] - ranked[0][0]) for way in ranked]
    if weights[0] / sum(weights) < SURE:
        return ()
    put = _written_right(book, words, doings[0], doing, things, ranked[0][1], little, like, left)
    found = whole(put) if put else ()
    if len(found) == 1 and len({d.role for d in found[0].dependencies}) < len(
            [role for role in ranked[0][1] if role != OF]):
        return ()  # (one of them was not heard after all)
    return tuple(replace(t, evidence=(*t.evidence, "guess", LOOSE)) for t in found) if len(
        found) == 1 else ()


def holds_together(line: str) -> float:
    """How well the forms of the words go with one another, in e's: the best way to say who is who
    in it, against words put beside one another by chance. ``0``: nothing can be told by them."""
    if (book := _book()) is None:
        return 0.0
    words = [w.group().casefold() for w in _WORD.finditer(line)]
    doings = [i for i, w in enumerate(words) if _doing(w) is not None and _readings(w)[0] == (
        _doing(w))]
    little = {i + 1: w for i, w in enumerate(words) if is_preposition(w)}
    things = [i for i, w in enumerate(words) if i not in doings[:1] and _nouns(w)
              and _readings(w)[0].part_of_speech in {"noun", "pronoun"}]
    # («в при», «к сожалею»: a little word that brings nothing)
    hang = sum(1 for i in little if i not in things and not (
        i < len(words) and _nouns(words[i])))
    if len(doings) != 1 or len(words) > _MOST or not 0 < len(things) < 5:
        return (-2.5 * len(doings) if doings else -6.0) - 6.0 * hang
    doing = _doing(words[doings[0]])
    told = max((way[0] for way in _ways(book, words, doings[0], doing, things, little)),
               default=-12.0)
    return (told / len(things) if told > -90 else -12.0) - 6.0 * hang


def _done_by_them(words, things, little, doing) -> bool:
    """A doing of many, a thing it is done to and no one of many beside it."""
    alone = [_nouns(words[i]) for i in things if i not in little]
    if doing.tense == "past" and not any(r[0].case == "accusative" for r in alone):
        return False
    return not any(r.number == "plural" and r.case == "nominative"
                   for i in things for r in _nouns(words[i])) and any(
        all(r.case != "nominative" for r in reads) for reads in alone)


def _ways(book, words, at: int, doing, things, little):
    """Every way to say who is who here, with how well the signs go with it."""
    may = [("subject", "direct_object", "indirect_object", "location", *((OF,) if (
        i - 1 in things and i not in little and any(
            r.case == "genitive" for r in _nouns(words[i]))) else ())) for i in things]
    for roles in product(*may):
        told_of = [role for role in roles if role != OF]
        if len(set(told_of)) < len(told_of) or "subject" not in roles:
            continue
        told = _told_with(book, doing.lemma, roles)
        for i, role in zip(things, roles, strict=True):
            before = little.get(i)
            place = book["things"].get(_nouns(words[i])[0].lemma, {})
            if role == OF:
                told += math.log(1 - WRONG) + _signs_say(book, None, signs_of(words, i, at))
            elif before is not None:
                counts = book["little"].get(before, {})
                told += math.log((counts.get(role, 0) + 0.05) / (sum(counts.values()) + 0.2))
            elif role == "location":
                # (a place told with no little word before it: the word was left out)
                told += math.log(WRONG * (0.8 if place else 0.1))
                told += math.log(1 if _nouns(words[i])[0].animacy != "animate" else 0.1)
                told += _signs_say(book, None, signs_of(words, i, at))
            else:
                told += _signs_say(book, role, signs_of(words, i, at))
        yield told, roles


def _written_right(book, words, at: int, doing, things, roles, little, like, left) -> str | None:
    """The line as it would be written, each word where it stood."""
    who = _nouns(words[things[roles.index("subject")]])[0]
    features = {"number": who.number or "singular"}
    if doing.tense == "past" or doing.mood is None and doing.aspect == "perfective":
        features["tense"] = "past"
        if features["number"] == "singular":
            features["gender"] = who.gender or "masculine"
    else:
        features |= {"tense": doing.tense or "present", "person": who.person or "third"}
        if doing.tense is None:
            features["tense"] = "present"
    put = list(words)
    put[at] = DEFAULT_MORPHOLOGY.inflect(doing.lemma, **features)
    for i, role in zip(things, roles, strict=True):
        reads, before = _nouns(words[i]), little.get(i)
        case = _STANDS.get(role)
        if role == "location":
            before, case = _place(book, reads[0].lemma, before, doing)
            put[i - 1 if i in little else i] = before if i in little else words[i]
        elif role == OF:
            continue
        elif before is not None:
            return None
        form = next((r.surface_form for r in reads if r.case == case), None) or (
            DEFAULT_MORPHOLOGY.inflect(reads[0].lemma, case=case, number=reads[0].number or (
                "singular")))
        if form is None:
            return None
        put[i] = f"{before} {form}" if role == "location" and i not in little else form
        for j in (i - 1, i + 1):
            if j in like and (j < i or i + 2 not in things):
                kept = DEFAULT_MORPHOLOGY.inflect(_readings(words[j])[0].lemma, case=case, **(
                    {"number": "plural"} if reads[0].number == "plural" else {
                        "number": "singular", "gender": reads[0].gender or "masculine"}))
                put[j] = kept or words[j]
    return None if put[at] is None else " ".join(
        w for i, w in enumerate(put) if i not in left) + "."


def _place(book, lemma: str, before: str | None, doing) -> tuple[str, str]:
    """«море» → «в» with the prepositional: as people put it, the more so with such a doing."""
    ways = {k: n for k, n in book["things"].get(lemma, {}).items()
            if before is None or k.split()[0] == before}
    if not ways:
        ways = {f"{before or 'в'} prepositional": 1}
    # («пошёл» goes with «в школу», «живёт» with «в школе»)
    case = book["where"].get(doing.lemma, {})
    every = sum(case.values())
    best = max(ways, key=lambda k: math.log(ways[k]) + 3 * math.log(
        (case.get(k.split()[1], 0) + 0.3) / (every + 1)))
    return tuple(best.split(" ", 1))
