"""«Захар в зале или в подвале», «Захар пьёт чай или кофе» (``DEBILGI_THOUGHT_ASKING``).

Which of the two is so is not told, but each follows where the other is not: that is kept, as what
people say themselves with «если» («Если Захар не в зале, то Захар в подвале»), and all that is
known of conditions works on it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought

EITHER = "either"
_OR = re.compile(r",?\s+(?:или|либо)\s+", re.I)
_OPENS = re.compile(r"^(?:или|либо)\s+", re.I)


def read(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    found = [reader(line) for line in as_conditions(text, reader)]
    return tuple(replace(t, evidence=(*t.evidence, EITHER)) for ts in found for t in ts) if (
        found and all(len(ts) == 1 for ts in found)) else ()


def as_conditions(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
                  ) -> tuple[str, ...]:
    """The two lines with «если» that a line with «или» comes to."""
    line = text.strip()
    if line.endswith("?") or not _OR.search(line) and not _OPENS.match(line):
        return ()
    halves = _OR.split(_OPENS.sub("", line.rstrip(".! ")))
    if len(halves) != 2 or any(re.search(r"[.!?;:]", h) for h in halves) or (
            "," in halves[0] or "," in halves[1]):
        return ()
    said, other = halves[0].split(), halves[1].split()
    for many in range(1, len(said) + 1):  # «пьёт чай | кофе»: how much the second stands for
        if said[:-many][-1:] == other[:1]:
            continue  # («в зале | в подвале»: not «в | в подвале»)
        pair = " ".join(said), " ".join((*said[:-many], *other))
        one, two = (reader(f"{_large(half)}.") for half in pair)
        if len(one) == len(two) == 1 and _apart_in_one(one[0], two[0], many == len(said)):
            break
    else:
        return ()
    found = []
    for first, second in (pair, pair[::-1]):
        if (denied := _denied(first)) is None:
            return ()
        found.append(f"Если {denied}, то {second}.")
    return tuple(found)


def _large(half: str) -> str:
    return half[:1].upper() + half[1:]


def _apart_in_one(one: ClauseThought, two: ClauseThought, whole: bool) -> bool:
    """The two say the same but for one piece; or each is a clause of its own."""
    if one.clause_kind != "statement" or two.clause_kind != "statement" or (
            # («Захар не пьёт чай или кофе»: neither of them, mostly)
            not whole and (one.negated or two.negated)) or (
            "modal" in {one.predicate_class, two.predicate_class}):
        return False  # («ты можешь петь или читать»: they are free to, the one or the other)
    if whole:
        return True
    if one.predicate.lemma != two.predicate.lemma:
        return False
    def held(thought):
        return {d.role: (d.argument.preposition, d.argument.head.lemma, *(
            m.lemma for m in d.argument.modifiers)) for d in thought.dependencies}
    a, b = held(one), held(two)
    return a.keys() == b.keys() and sum(a[k] != b[k] for k in a) == 1


def _denied(clause: str) -> str | None:
    """«Захар пьёт чай» → «Захар не пьёт чай»; with no doing, «не» goes before what is told."""
    words = clause.split()
    if nots := [i for i, w in enumerate(words) if w.casefold() == "не"]:
        # («Захар не спит» → «Захар спит»)
        return None if len(nots) > 1 else " ".join(
            w for i, w in enumerate(words) if i != nots[0])
    readings = [DEFAULT_MORPHOLOGY.parse_word(w) for w in words]
    at = next((i for i, r in enumerate(readings) if r and r[0].part_of_speech == "verb"), None)
    if at is None and len(words) > 1:
        at = next((i for i, r in enumerate(readings) if i and r and r[0].part_of_speech in {
            "preposition", "adverb", "adjective", "participle", "noun"}), None)
    return None if at is None else " ".join((*words[:at], "не", *words[at:]))


__all__ = ["EITHER", "as_conditions", "read"]
