"""A piece set in a line by commas and opened by a word that opens pieces («Книга, которую я
купил, лежит на столе»): the piece tells a thought of its own, which the line read whole lets go.

Which words open pieces is not written here: ``books/openers.<lang>.json`` holds those that stand
after a comma far more often than their own frequency asks, in long pieces of live text
(``data/probe/links.py``). Where the opening word points back to the thing named just before the
comma (it takes that thing's gender and number), the piece is read with that thing in its place
(«которую я купил» → «я купил книгу»), in the case the opening word had in the piece."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_BOOKS = Path(__file__).resolve().parents[3] / "books"
_PIECE = re.compile(r",\s*([^,;:.!?()]+?)\s*(?=[,.;!?]|$)")


@lru_cache(maxsize=1)
def openers() -> frozenset[str]:
    try:
        return frozenset(json.loads((_BOOKS / "openers.ru.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return frozenset()


def _pointing_back(word: str, before: str):
    """The reading of ``word`` that takes the gender and number of ``before``, and its case."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    things = [r for r in DEFAULT_MORPHOLOGY.parse_word(before.casefold())
              if r.part_of_speech in {"noun", "proper_noun"}]
    for one in DEFAULT_MORPHOLOGY.parse_word(word.casefold()):
        f = one.features()
        if "Apro" not in one.grammemes or not f.get("case"):
            continue
        for thing in things:
            g = thing.features()
            if f.get("number") == g.get("number") and (
                    f.get("number") == "plural" or f.get("gender") == g.get("gender")):
                return thing, f["case"]
    return None


def pieces(line: str) -> tuple[str, ...]:
    """Each piece of ``line`` that tells a thing of its own, written as a line by itself."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    told = []
    for found in _PIECE.finditer(line):
        words = found.group(1).split()
        if len(words) < 3 or words[0].casefold() not in openers():
            continue
        before = re.findall(r"[\w-]+", line[:found.start()])
        if not before or before[0].casefold() in openers() and "," not in line[:found.start()]:
            continue  # («Если Вася не купил молоко, то …»: here the line itself goes on)
        back = _pointing_back(words[0], before[-1])
        if back is None:
            continue
        thing, case = back
        put = DEFAULT_MORPHOLOGY.inflect(thing.lemma, case=case, number=thing.features().get(
            "number")) or before[-1]
        said = " ".join([put, *words[1:]])
        told.append(said[:1].upper() + said[1:] + ".")
    return tuple(told)


def without_pieces(line: str) -> str:
    """The line with the pieces it holds taken out («Книга лежит на столе»)."""
    out = line
    for found in reversed(list(_PIECE.finditer(line))):
        words = found.group(1).split()
        if len(words) >= 3 and words[0].casefold() in openers() and re.findall(
                r"[\w-]+", line[:found.start()]) and _pointing_back(
                words[0], re.findall(r"[\w-]+", line[:found.start()])[-1]):
            end = found.end() + (1 if found.end() < len(line) and line[found.end()] == "," else 0)
            out = out[:found.start()] + out[end:]
    return out
