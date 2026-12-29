"""What each line of a text is: plain text, a heading, an item of a list, a row of a table, a
formula or code (``DEBILGI_THOUGHT_LOOSE``).

It is told by how the line looks: what it opens and ends with, how its signs stand to its letters,
what is over and under it. What each sign is worth was learnt from texts whose authors marked the
parts themselves; the marks were taken off before the line was looked at
(``scripts/offline/learnt/shapes.py``, ``books/shapes.ru.json.gz``). Then every line is looked at
again knowing what its neighbours seem to be, for an item seldom stands alone."""

from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache

from debilgi.language import by_places as places
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.tokenizer import in_general, is_sign, pieces_as_written

SHAPES = ("text", "head", "item", "table", "formula", "code")
_LETTERS = re.compile(r"\b(?:latin1?|word|verb)\b")  # signs that go by the alphabet
_ROOM = 400  # letters of a line that are looked at


@lru_cache(maxsize=1)
def weights() -> tuple[dict[str, float], dict[str, float]]:
    """What the signs are worth at the first look and at the second one, «shape sign» → worth."""
    try:
        with gzip.open(places._BOOKS / "shapes.ru.json.gz", "rt", encoding="utf-8") as told:
            first, again = json.load(told)
            return first, again
    except (OSError, ValueError):
        return {}, {}


@lru_cache(maxsize=100_000)
def _kind(piece: str) -> str:
    if is_sign(piece):
        return "sign"
    if piece[0].isdigit():
        return "number"
    if not piece[0].isalpha():
        return "p" + piece[0] if len(piece) == 1 else "address"
    if not re.search("[а-яё]", piece.casefold()):
        return "latin" if len(piece) > 1 else "latin1"
    return "verb" if any(r.part_of_speech == "verb"
                         for r in DEFAULT_MORPHOLOGY.parse_word(piece.casefold())[:2]) else "word"


def _glued(line: str) -> set[str]:
    """What stands with no space between, letters told as «a» and numbers as «0»: «a(», «).a»."""
    found = set()
    for run in line.split():
        drawn = re.sub(r"[^\W\d_]+", "a", re.sub(r"\d+", "0", run))
        found.update(f"glue {drawn[i:i + n]}" for n in (2, 3) for i in range(len(drawn) - n + 1))
        if re.search(r"[^\W\d_A-ZА-ЯЁ][A-ZА-ЯЁ]", run):
            found.add("camel")
    return found


def signs(lines: list[str], at: int) -> list[str]:
    """What is seen of a line and of those next to it."""
    line = lines[at][:_ROOM]
    bare, pieces = line.strip(), pieces_as_written(line)
    if not pieces:
        return []
    kinds, n = [_kind(p) for p in pieces], len(pieces)
    end = "a" if bare[-1].isalnum() else bare[-1]
    found = [
        "any", f"n {n if n < 4 else 4 + min(6, n // 4)}", f"first {kinds[0]}",
        f"first2 {'/'.join(kinds[:2])}", f"last {kinds[-1]}", f"end {end}",
        f"upper {bare[0].isupper()}", f"lower {bare[0].islower()}",
        f"indent {min(4, (len(line) - len(line.lstrip())) // 2)}",
        f"all upper {bare.isupper() and len(bare) > 3}",
        f"gaps {min(3, len(re.findall(r'  +', bare)))}",
        f"share p {int(5 * sum(k[0] == 'p' for k in kinds) / n)}",
        f"opens {in_general(pieces[0].casefold())}", f"end n {end} {min(n // 3, 4)}",
        f"first end {kinds[0]} {end}"]
    found += [f"share {k} {int(5 * kinds.count(k) / n)}"
              for k in ("sign", "number", "latin", "latin1", "verb", "word")]
    found += [f"has {k}" for k in sorted(set(kinds)) if k[0] == "p" or k in {"sign", "address"}]
    found += [f"char {c}" for c in sorted(set(bare)) if not c.isalnum() and not c.isspace()]
    found += sorted(_glued(line))
    for step in (-1, 1):
        near = pieces_as_written(lines[at + step][:200]) if 0 <= at + step < len(lines) else ()
        last = "" if not near else "a" if near[-1][0].isalnum() else in_general(near[-1])
        found += [f"{step} {_kind(near[0]) if near else 'blank'} {last}",
                  f"{step} n {min(6, len(near) // 4) if near else '-'}"]
    return found


def unlettered(found: list[str]) -> list[str]:
    """The same with the alphabet hidden: only the drawing of the line is left."""
    return [s for s in found if not _LETTERS.search(s) and not s.startswith("opens ")]


def around(found: list[str], told: list[str | None], at: int) -> list[str]:
    """The signs of a line with what it and those next to it seemed to be at the look before."""
    near = [told[at + d] or "-" if 0 <= at + d < len(told) else "-" for d in (-3, -2, -1, 1, 2, 3)]
    up, down, me = near[2], near[3], told[at]
    return [*found, f"up {up}", f"down {down}", f"both {up} {down}", f"up2 {near[1]} {up}",
            f"down2 {down} {near[4]}", f"me {me}", f"all {up} {me} {down}",
            *(f"near {c} {near.count(c)}" for c in sorted(set(near)))]


def best(worth: dict[str, float], found: list[str]) -> str:
    return max(SHAPES, key=lambda shape: sum(worth.get(f"{shape} {s}", 0.0) for s in found))


def shapes(text: str) -> tuple[tuple[str, str], ...]:
    """The lines of a text that hold anything, each with what it is, in their order."""
    first, again = weights()
    if not first:
        return tuple(("text", line) for line in text.split("\n") if line.strip())
    lines = text.split("\n")
    found = [signs(lines, i) for i in range(len(lines))]
    full = [i for i, one in enumerate(found) if one]  # (an empty line is only seen by the others)
    told: list[str | None] = [best(first, found[i]) for i in full]
    told = [best(again, around(found[i], told, k)) for k, i in enumerate(full)]
    return tuple((str(shape), lines[i]) for shape, i in zip(told, full, strict=True))


__all__ = ["SHAPES", "around", "best", "shapes", "signs", "unlettered", "weights"]
