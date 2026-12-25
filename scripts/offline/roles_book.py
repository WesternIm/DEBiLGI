"""What tells who is who in a line, counted on lines the agent reads with no doubt.

Each place in a doing (who does it, what it is done to, where) is told by several signs at once:
the form of the word, whether it goes with the doing, whether it is alive, where it stands. How
far each sign can be trusted is not written anywhere; here it is counted on ordinary lines that
were read in full, so that a line whose signs do not agree can be weighed (``loose_reading.py``).
Also counted: which little word people put before a thing when they tell a place by it.

    python scripts/offline/roles_book.py lines.json[.gz] book.roles.json [how many lines to read]
"""

from __future__ import annotations

import functools
import gzip
import json
import multiprocessing
import random
import re
import sys
from collections import Counter

ROLES = ("subject", "direct_object", "indirect_object", "location", "topic")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def _seen(line: str) -> list:
    from debilgi.language import loose_reading as loose
    from debilgi.language.semantic_graph import read_thoughts

    try:
        thoughts = read_thoughts(line, perspective="user")
    except Exception:
        return []
    words = [w.group() for w in _WORD.finditer(line)]
    if len(thoughts) != 1 or thoughts[0].predicate_class != "lexical" or (
            thoughts[0].clause_kind != "statement" or thoughts[0].negated or len(words) > 10):
        return []
    thought = thoughts[0]
    doing = [i for i, w in enumerate(words) if loose.reads_as(w, "verb", thought.predicate.lemma)]
    if len(doing) != 1:
        return []
    told = []
    for d in thought.dependencies:
        role = "topic" if d.role == "instrumental" or d.role == "direct_object" and (
            d.argument.grammatical_case == "instrumental") else d.role
        at = [i for i, w in enumerate(words)
              if w.casefold() == d.argument.head.surface.casefold()]
        if role in ROLES and len(at) == 1 and (signs := loose.signs_of(words, at[0], doing[0])):
            if role == "direct_object" and signs["form"] == "instrumental":
                role = "topic"  # («работает врачом»)
            put = d.argument.preposition and loose.thing(words[at[0]], d.argument.preposition)
            told.append((role, d.argument.preposition or "", signs, put[1] if put else ""))
    return [(thought.predicate.lemma, told)] if told else []


def _placed(lines: list[str]) -> Counter:
    from debilgi.language import loose_reading as loose

    found: Counter = Counter()
    for line in lines:
        words = [w.group().casefold() for w in _WORD.finditer(line)]
        for before, word in zip(words, words[1:], strict=False):
            if loose.is_preposition(before) and (thing := loose.thing(word, before)):
                found[(thing[0], before, thing[1])] += 1
    return found


def _used(lines: list[str]) -> Counter:
    return Counter(w.group().casefold().replace("ё", "е") for x in lines
                   for w in _WORD.finditer(x))


def _slipped(task: tuple[list[str], dict[str, int]]) -> Counter:
    """How people slip: words nobody knows with just one that people use a slip away."""
    from debilgi.language import loose_reading as loose

    odd, words = task
    found: Counter = Counter()
    for word in odd:
        if loose.is_word(word):
            continue
        meant = {(slip, w) for slip, w in loose.near(word) if words.get(w, 0) > 4}
        if len({w for _, w in meant}) == 1 and loose.is_word(next(iter(meant))[1]):
            found[min(meant)[0]] += 1
    return found


def main() -> None:
    source, target = sys.argv[1:3]
    many = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
    with (gzip.open if source.endswith(".gz") else open)(source, "rt", encoding="utf-8") as f:
        lines = [x for x in json.load(f) if isinstance(x, str)]
    from debilgi.config import apply_thought_profile

    apply_thought_profile()
    random.Random(7).shuffle(lines)
    signs = {role: {} for role in ROLES}
    little: dict[str, Counter] = {}
    used: Counter = Counter()
    doings: dict[str, Counter] = {}
    where: dict[str, Counter] = {}
    with multiprocessing.Pool() as pool:
        for found in pool.imap_unordered(_seen, lines[:many], chunksize=200):
            for doing, told in found:
                doings.setdefault(doing, Counter())["|".join(sorted(r for r, *_ in told))] += 1
                for role, preposition, one, case in told:
                    if role == "location" and case:
                        where.setdefault(doing, Counter())[case] += 1
                    if preposition:
                        little.setdefault(preposition, Counter())[role] += 1
                        continue
                    for name, value in one.items():
                        signs[role].setdefault(name, Counter())[value] += 1
        placed: Counter = Counter()
        for part in pool.imap_unordered(
                _placed, [lines[i:i + 4000] for i in range(0, len(lines), 4000)]):
            placed.update(part)
        for part in pool.imap_unordered(
                _used, [lines[i:i + 4000] for i in range(0, len(lines), 4000)]):
            used.update(part)
        words = {w: n for w, n in used.items() if n > 2}
        slips = Counter()
        odd = [w for w, n in used.items() if len(w) > 4]
        for part in pool.imap_unordered(_slipped, [
                (odd[i:i + 1000], words) for i in range(0, len(odd), 1000)]):
            slips.update(part)
    things: dict[str, dict[str, int]] = {}
    for (thing, before, case), n in placed.items():
        if n > 2 and _plain(thing):
            things.setdefault(thing, {})[f"{before} {case}"] = n
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    lemmas = Counter()
    for word, n in words.items():
        if _plain(word):
            best = DEFAULT_MORPHOLOGY.best(word)
            lemmas[(best.lemma if best else word).replace("ё", "е")] += n
    book = {"signs": signs, "lemmas": {w: n for w, n in lemmas.items() if n > 2},
            "little": little, "things": things, "where": where,
            "words": {w: n for w, n in words.items() if _plain(w)},
            "slips": {k: n for k, n in slips.items() if n > 1},
            "holds": _holds(lines),
            "doings": {k: v for k, v in doings.items() if sum(v.values()) > 1}, "lines": many}
    with open(target, "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _plain(word: str) -> bool:
    """A word of the language, and nobody's name."""
    from debilgi.language.loose_reading import is_word
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return is_word(word) and not any({"Surn", "Patr", "Name"} & set(
        r.grammemes) for r in DEFAULT_MORPHOLOGY.parse_word(word)[:1])


def _holds(lines) -> list[str]:
    """Words that hold an opinion or what one knows: people put «, что» after them often."""

    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    @functools.cache
    def lemma(word: str) -> str:
        best = DEFAULT_MORPHOLOGY.best(word)
        return word if best is None else best.lemma

    met, held = Counter(), Counter()
    for line in lines:
        line = line.casefold()
        met.update({lemma(w) for w in re.findall(r"[а-яё]+", line)})
        held.update({lemma(w) for w in re.findall(r"([а-яё]+)\s*,\s*(?:что|будто)\b", line)})
    return sorted(w for w, n in held.items() if n > 4 and n / met[w] > 0.04)


if __name__ == "__main__":
    main()
