r"""«\(\frac{x}{2} \le \sqrt{3}\)»: a formula in the marks it is printed by, as the same formula in
a line of signs: «(x/2) ≤ √(3)».

What mark is written how is told by a lesson (``marked.txt``): what is written on the left, with
places in it, and the same in signs on the right. The code knows only what holds for all such
marks: a mark begins with ``\``, and what belongs to it stands in brackets or is the one sign after
it. A text with a mark no line tells of is left as it is: half a formula is worse than none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from debilgi.reckoning.asked import lesson_path

_MARK = re.compile(r"\\(?:[A-Za-z]+|.)", re.DOTALL)
_PLACE = re.compile(r"\{([A-Z])\}")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_ONE = re.compile(r"\d+(?:[.,]\d+)?|\w|[∞°]")
_MARKED = re.compile(r"\\(?:[(\[]|[A-Za-z]+)")
_AS_TYPED = str.maketrans({"–": "-", "−": "-", "—": "-", "·": "*", "\xa0": " "})
_BETWEEN = re.compile(r"(?<=[\d)])\s*[·–−]\s*(?=[\d(])")
_RECKONED = re.compile(
    r"[\d)]\s*(?:[·*/+=^×]|\s:(?=\s)|[–−-]\s*\()\s*[\d(]|=\s*$")
_FORMULA = re.compile(r"\\[(\[](.*?)\\[)\]]", re.DOTALL)
_LONG = 4000


class _Unknown(Exception):
    """Written with a mark no line of the lesson tells of."""


@dataclass(frozen=True)
class _Way:
    """How one thing is written: signs as they stand, and between them the places by name."""

    parts: tuple[tuple[bool, str], ...]  # (is it a place, its name or the signs)
    said: str


@lru_cache(maxsize=2)
def _ways(path: str, _changed: int) -> dict[str, tuple[_Way, ...]]:
    ways: dict[str, list[_Way]] = {}
    for line in open(path, encoding="utf-8"):  # noqa: SIM115
        if line.startswith("#") or " →" not in line:
            continue
        written, said = line.rstrip("\n").split(" →", 1)
        parts, at = [], 0
        for m in _PLACE.finditer(written):
            if m.start() > at:
                parts.append((False, written[at:m.start()]))
            parts.append((True, m[1]))
            at = m.end()
        if at < len(written):
            parts.append((False, written[at:]))
        first = next(p for is_place, p in parts if not is_place)
        mark = _MARK.match(first)
        ways.setdefault(mark[0] if mark else first[0], []).append(
            _Way(tuple(parts), said.strip().replace("@", " ")))
    # (what is told of more of the line comes first)
    return {k: tuple(sorted(v, key=lambda w: -sum(len(p) for _, p in w.parts)))
            for k, v in ways.items()}


def _lesson() -> dict[str, tuple[_Way, ...]]:
    path = lesson_path().with_name("marked.txt")
    try:
        return _ways(str(path), path.stat().st_mtime_ns)
    except OSError:
        return {}


def _group(text: str, at: int) -> int | None:
    """Where the bracket at ``at`` ends."""
    depth = 0
    for i in range(at, len(text)):
        if text[i] == "\\":
            continue
        if i and text[i - 1] == "\\":
            continue
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return i
    return None


def _belongs(text: str, at: int, ways) -> tuple[str, int] | None:
    """What stands in a place at ``at``: all in the brackets, or one sign, or one mark's own."""
    while at < len(text) and text[at].isspace():
        at += 1
    if at >= len(text):
        return None
    if text[at] == "{":
        end = _group(text, at)
        return None if end is None else (_said(text[at + 1:end], ways).strip(), end + 1)
    if text[at] == "\\":
        said, end = _marked(text, at, ways, "")
        return said.strip(), end
    return (text[at], at + 1) if text[at].isalnum() else None


def _put(way: _Way, found: list[tuple[str, str]]) -> str:
    said, rest = way.said, list(found)
    out = []
    for i, ch in enumerate(said):
        name = next((n for n, (place, _) in enumerate(rest) if place == ch), None)
        alone = not (said[i - 1:i].isalpha() or said[i + 1:i + 2].isalpha())
        if name is None or not alone:
            out.append(ch)
            continue
        what = rest[name][1]
        if ch == "N":  # (numbers go in the order they stand)
            rest.pop(name)
        held = said[i - 1:i] == "(" and said[i + 1:i + 2] == ")"
        out.append(what if held or _ONE.fullmatch(what) else f"({what})")
    return "".join(out)


def _marked(text: str, at: int, ways, before: str) -> tuple[str, int]:
    """(what the mark at ``at`` says, where it ends)"""
    mark = _MARK.match(text, at)
    if mark is None:
        raise _Unknown
    return _by_a_way(text, at, ways, ways.get(mark[0], ()), before) or _none()


def _none():
    raise _Unknown


def _by_a_way(text, at, ways, own, before) -> tuple[str, int] | None:
    for way in own:
        found, i, parts = [], at, way.parts
        if parts[0][0]:  # (what stands before it belongs to it as well)
            number = re.search(r"(?<![\w.,^_])\d+\s*$", before)
            if number is None:
                continue
            found.append(("N", number[0].strip()))
            parts = parts[1:]
        for is_place, part in parts:
            if not is_place:
                while part[0] != " " and text[i:i + 1].isspace() and i > at:
                    i += 1
                if not text.startswith(part, i) or part[-1].isalpha() and part[0] == "\\" and (
                        text[i + len(part):i + len(part) + 1].isascii()
                        and text[i + len(part):i + len(part) + 1].isalpha()):
                    break
                i += len(part)
                continue
            if text[i - 1:i] == "[":  # («\sqrt[3]{x}»: up to the bracket's end)
                end = text.find("]", i)
                one = None if end < 0 else (_said(text[i:end], ways).strip(), end)
            else:
                one = _belongs(text, i, ways)
            if one is None or part == "N" and not _NUMBER.fullmatch(one[0]):
                break
            found.append((part, one[0]))
            i = one[1]
        else:
            said = _put(way, found)
            return ("\0" + said if way.parts[0][0] else said), i
    return None


def _said(text: str, ways) -> str:
    out, at = "", 0
    while at < len(text):
        ch = text[at]
        if ch in "\\^_":
            found = _marked(text, at, ways, out) if ch == "\\" else _by_a_way(
                text, at, ways, ways.get(ch, ()), out)
            if found is None:
                out, at = out + ch, at + 1
                continue
            said, at = found
            if said.startswith("\0"):  # (the number before it was taken into it)
                out, said = re.sub(r"\d+\s*$", "", out), said[1:]
            out += said
            if ch == "^" and said[-1:].isdigit() and text[at:at + 1].isdigit():
                out += "*"  # («x^53^x» is printed as x³2ˣ)
        elif ch == "{":
            end = _group(text, at)
            if end is None:
                raise _Unknown
            out, at = out + _said(text[at + 1:end], ways), end + 1
            if re.search(r"\^\d+$", out) and re.match(r"[{\s]*\d", text[at:]):
                out += "*"
        else:
            out, at = out + ch, at + 1
    return out


def _of_marks(text: str, ways) -> str:
    """What stands between formulas: only a mark says something there («10^24» is as it is)."""
    return _said(text, {k: v for k, v in ways.items() if k[0] == "\\"}) if "\\" in text else text


def _as_reckoned(text: str) -> str:
    """«36 · (98 – 47) : 17 =»: signs as they are set in a book, where something is reckoned."""
    if len(text) > _LONG or not _RECKONED.search(text):
        return text
    text = _BETWEEN.sub(lambda m: m[0].translate(_AS_TYPED), text)
    return text + " ?" if text.rstrip().endswith("=") else text


def in_signs(text: str) -> str:
    """What is written as in a book, with the signs a line is reckoned by."""
    return _as_reckoned(_of_a_print(text))


@lru_cache(maxsize=1024)
def _of_a_print(text: str) -> str:
    r"""The text with its formulas in a line of signs; the same text where there are none, or where
    one of them can't be put so (a path «C:\new» is none)."""
    if "\\" not in text or len(text) > _LONG or "```" in text or not _MARKED.search(text):
        return text
    ways, text = _lesson(), text.replace("\xad", "")
    parts = _FORMULA.split(text)  # (every second one is a formula; with none marked, all is one)
    try:
        said = "".join(
            _said(part.translate(_AS_TYPED), ways) if n % 2 or len(parts) == 1 else
            _of_marks(part, ways) for n, part in enumerate(parts))
    except (_Unknown, RecursionError):
        return text
    said = re.sub(r",?\s*;\s*", "; ", said) if r"\\" in text else said
    said = re.sub(r"\(\(([^()]*)\)\)", r"(\1)", said)
    return re.sub(r"[ \t\xa0\u202f]+", " ", said).strip(" ;")


__all__ = ["in_signs"]
