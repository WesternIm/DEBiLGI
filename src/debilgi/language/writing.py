"""How a line is written, apart from what it says (``DEBILGI_THOUGHT_LOOSE``): «п.р.и.в.е.т.»,
«cобaкa cпит», «мышышка», «кшка спит».

There is no key for each way of writing. A line with words nobody knows is tried as written
otherwise: letters set apart are put together, a sign inside a word is a letter that looks like it
(what looks like what was seen once, ``scripts/offline/looks_book.py``) or one that makes words of
the line, what is said twice in a row is said once, a letter was lost. One way is taken for the
line when it turns words that nobody knows into words that people use; when it does not, or when
two would do as well, the line stays as it is. A slip put right is only a guess at what was meant.

A name written with signs in it («Meg@Tr0n») is one name and is kept as it was written; what
nobody knows and everybody writes so («iPhone», «2,5 кг», «т.е.») is left alone.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language.loose_reading import _book, near
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought

_TWO_STROKES = re.compile(r"(?<=[^\s-])\s+--\s+(?=[^\s-])")
_LETTER = re.compile(r"[а-яё]", re.I)
_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.I)
_EDGE = ".,!?…:;()\"'«»„“”–—-*~"
_LEAST = 3  # letters set apart; «т.е.», «и о» are written so by everyone
_WAYS = 10  # ways to put one word right that are looked at
_LINES = 8  # and of the line
_SURE = -2.3  # a word seldom said, a slip away that few make, is no likelier than a new word
_CLEAR = 1.0  # a way no likelier than that than another is not clear
_ANY = 0.35  # how much a sign looks like a letter it was never seen to look like


@dataclass(frozen=True)
class Written:
    text: str
    sure: bool  # nothing but the way of writing was changed


def _looks() -> dict[str, dict[str, float]]:
    from debilgi.language.distributional import ready_book

    path = ready_book("book.looks.json")
    try:
        return _seen(str(path), path.stat().st_mtime_ns)
    except OSError:
        return {}


@lru_cache(maxsize=2)
def _seen(path: str, _changed: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=20_000)
def _known(word: str) -> bool:
    word = word.casefold()
    return len(word) > 1 and (
        DEFAULT_MORPHOLOGY.knows(word) or _heard(word)) or word in "аивксуояж"


def _heard(word: str) -> bool:
    """A word people use though no dictionary has it («норм»)."""
    from debilgi.language.heard_forms import form_key, heard

    book = heard()
    return book is not None and form_key(word) in book.common


def _used(word: str) -> float:
    """How often people say it, in this form or in others, in e's."""
    if (book := _book()) is None:
        return 0.0
    word = word.casefold().replace("ё", "е")
    best = DEFAULT_MORPHOLOGY.best(word)
    of_it = book["lemmas"].get(best.lemma.replace("ё", "е"), 0) if best is not None else 0
    return math.log(book["words"].get(word, 0) + 0.1 * of_it + 0.1)


def _parts(token: str) -> tuple[str, str, str]:
    """(what stands before a word, the word, what stands after it)"""
    body = token.strip(_EDGE)
    at = token.find(body) if body else len(token)
    return token[:at], body, token[at + len(body):]


def _odd(token: str) -> bool:
    """A word written so that nobody knows it."""
    body = _parts(token)[1]
    return bool(_LETTER.search(body)) and not _known(body) and not body.isdigit()


# --- letters set apart ---------------------------------------------------------------------------


def _together(line: str) -> str | None:
    """«к.а.к. д.е.л.а.», «к а к   д е л а»: one and the same between all the letters."""
    one = r"(?<![^\W_])[^\W\d_]"  # a letter by itself
    end = r"(?![^\W_])"
    for mark in dict.fromkeys(re.findall(rf"{one}(\W|_)(?=[^\W\d_]{end})", line)):
        sign = re.escape(mark)
        last = "" if mark.isspace() else f"{sign}?"
        apart = re.findall(rf"{one}(?:{sign}[^\W\d_]{end}){{{_LEAST - 1},}}", line)
        if all(_known(ch) for run in apart for ch in run if ch.isalpha()):
            continue  # («а я в Кемерове»: three words)
        # (then a word of two letters is written so as well)
        put = re.sub(rf"{one}(?:{sign}[^\W\d_]{end})+{last}",
                     lambda m, mark=mark: m[0].replace(mark, ""), line)
        return re.sub(r"\s{2,}", " ", put)
    return None


# --- signs for letters ---------------------------------------------------------------------------


def _in_letters(line: str) -> str | None:
    """«cобaкa», «с0бак@»: each sign that is no letter of ours stands for one."""
    tokens = line.split(" ")
    ours = [t for t in tokens if _LETTER.search(t)]
    if not ours:
        return None
    looks = _looks()
    mixed = [t for t in ours if re.search(r"[^а-яё\W]|[^\s\w]", _parts(t)[1], re.I) and (
        not _plainly(t))]
    if not mixed:
        return None
    # (the signs of all the words at once: «в@р3жку» tells what «@» is in «д3в0чк@»)
    ways: list[tuple[float, dict, dict]] = [(0.0, {}, {})]
    for token in sorted(set(mixed), key=len, reverse=True):
        before, body, after = _bounds(token)
        goes = []
        for score, stands, so_far in ways:
            for told, said, more in _spelled(body, looks, stands):
                goes.append((score + told, {**stands, **more},
                             {**so_far, token: before + said + after}))
        if goes:
            ways = sorted(goes, key=lambda way: -way[0])[:60]
    if not ways[0][2] or len(ways) > 1 and ways[0][0] - ways[1][0] < _CLEAR / 4:
        return None
    _, meant, put = ways[0]
    for token in tokens:  # («kak дeлa»: a whole word of such signs beside others)
        body = _parts(token)[1]
        if token not in put and body and not _LETTER.search(body) and all(
                ch in meant or looks.get(ch) for ch in body) and any(ch.isalpha() for ch in body):
            before, body, after = _bounds(token)
            found = _spelled(body, looks, meant)
            if found and all(meant.get(a) == b or looks.get(a, {}).get(b, 0) > 0.7
                             for a, b in zip(body, found[0][1].lower(), strict=True)):
                put[token] = before + found[0][1] + after
    return " ".join(put.get(t, t) for t in tokens) if put else None


def _plainly(token: str) -> bool:
    """«10км», «3-й», «кот-2», «и/или», «2,5»: signs that are what they are."""
    body = _parts(token)[1]
    if (within := re.sub(r"^\W+|\W+$", "", body)) != body and (_known(within) or not within):
        return True  # («Бывает😂»)
    return bool(re.fullmatch(r"\d+(?:[.,:/-]\d+)*-?[а-яё]{0,4}\.?|\d{2,}-?[а-яё]+|"
                             r"[а-яё]+(?:[-/.][а-яё]+)+|[а-яё]+-?\d+", body, re.I)) or (
        bool(re.search(r"://|\.\w{2,}/", body)))


def _bounds(token: str) -> tuple[str, str, str]:
    """As ``_parts``; a sign at the edge that may be a letter belongs to the word («@вто»)."""
    body = token.strip(".,!?…:;()\"'«»„“”–—-~")
    at = token.find(body)
    return token[:at], body, token[at + len(body):]


def _spelled(body: str, looks, meant) -> list[tuple[float, str, dict[str, str]]]:
    """(how likely, the word, what each sign is in it), the likeliest first, of the words people
    use that the signs may stand for."""
    marks = [i for i, ch in enumerate(body) if not _LETTER.match(ch)]
    if len(marks) == len(body) and len(body) < 2:
        return []
    may = {}
    for ch in {body[i] for i in marks}:
        seen = {**{k: v * 0.95 for k, v in looks.get(ch.lower(), {}).items()}, **looks.get(ch, {})}
        may[ch] = {meant[ch]: 1.0} if ch in meant else {
            **dict.fromkeys(_RUSSIAN, _ANY), **{k: v for k, v in seen.items() if k in _RUSSIAN}}
    shape = [None if i in marks else ch.lower().replace("ё", "е") for i, ch in enumerate(body)]
    words = list(_of_length(len(body)))
    if all(body[i] in meant for i in marks):
        words.append("".join(meant.get(ch, ch) for ch in body.lower()).replace("ё", "е"))
    found: dict[str, tuple[float, dict]] = {}
    for said in words:
        stands: dict[str, str] = {}
        if all(stands.setdefault(ch, x) == x if y is None else x == y
               for ch, x, y in zip(body, said, shape, strict=True)) and all(
                x in may[ch] for ch, x in stands.items()) and _known(said):
            # (one sign is one letter, and two signs are seldom the same one)
            told = 0.6 * _used(said) + 4 * sum(
                math.log(may[ch][x]) for ch, x in stands.items() if ch not in meant)
            found[said] = told - 2 * (len(stands) - len(set(stands.values()))), stands
    # (a letter written as itself stays as it is: «ё»)
    return sorted(((told, _as_was(body, said), stands) for said, (told, stands) in found.items()),
                  key=lambda way: -way[0])[:12]


def _as_was(body: str, said: str) -> str:
    said = "".join("ё" if a.lower() == "ё" else b for a, b in zip(body, said, strict=True))
    return said.capitalize() if body[:1].isupper() and not body.isupper() else said


def _of_length(size: int) -> tuple[str, ...]:
    book = _book()
    return () if book is None else _by_length(id(book)).get(size, ())


@lru_cache(maxsize=2)
def _by_length(_book_id: int) -> dict[int, tuple[str, ...]]:
    found: dict[int, list[str]] = {}
    for word in _book()["words"]:
        if "-" not in word:
            found.setdefault(len(word), []).append(word)
    return {size: tuple(words) for size, words in found.items()}


_RUSSIAN = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


# --- one word put right --------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _said_once(word: str) -> str | None:
    """«мышышка», «умерерла»: what is said twice in a row is said once."""
    seen, line = {word}, [word]
    for _ in range(3):
        after = []
        for one in line:
            for size in (1, 2, 3):
                for i in range(len(one) - 2 * size + 1):
                    if one[i:i + size] == one[i + size:i + 2 * size]:
                        put = one[:i] + one[i + size:]
                        if put not in seen:
                            seen.add(put)
                            after.append(put)
        if known := [w for w in after if _known(w) and len(w) > 2]:
            return max(known, key=_used)
        line = after
    return None


@lru_cache(maxsize=4096)
def _meant(word: str) -> tuple[tuple[float, str], ...]:
    """What a word nobody knows may have been meant to be, the likeliest first. That letters were
    lost is as likely as any other slip, and two of them less than one."""
    book = _book()
    if book is None or len(word) < 3:
        return ()
    word, slips, used = word.replace("ё", "е"), book["slips"], book["words"]
    every = sum(slips.values()) or 1
    found: dict[str, float] = {}
    for slip, one in set(near(word)):
        if used.get(one, 0) > 1 or DEFAULT_MORPHOLOGY.knows(one):
            lost = slip.startswith(">")
            share = math.log((slips.get(slip, 0) + every * (0.002 if lost else 0.0002)) / every)
            found[one] = max(found.get(one, -99), 0.6 * _used(one) + 0.5 * share)
    if len(word) > 3:
        for one, n in used.items():
            if len(one) == len(word) + 2 and one[0] == word[0] and n > 2 and _inside(word, one):
                found.setdefault(one, 0.6 * _used(one) - 6.5)
    return tuple(sorted(((s, w) for w, s in found.items()), reverse=True)[:_WAYS])


def _inside(word: str, one: str) -> bool:
    letters = iter(one)
    return all(ch in letters for ch in word)


# --- the line ------------------------------------------------------------------------------------


@lru_cache(maxsize=8192)
def plain(line: str) -> str:
    """The line in the usual writing, where only the way it is written was odd."""
    line = _TWO_STROKES.sub(" — ", line)  # («Искусство -- это память»)
    if len(line) > 400 or "://" in line or not any(map(_odd, line.split())) and not re.search(
            r"(?<![^\W_])[^\W_](\W|_)[^\W_]\1[^\W_](?![^\W_])", line):
        return line
    put = line
    if (one := _together(put)) and _better(put, one):
        put = one
    if (one := _in_letters(put)) and _better(put, one):
        put = one
    words = put.split(" ")
    for n, token in enumerate(words):
        before, body, after = _parts(token)
        if body and _odd(token) and _WORD.fullmatch(body) and not (
                body.isupper() and not line.isupper()) and (  # («ТАИИ»: first letters)
                once := _said_once(body.casefold())):
            capital = body[0].isupper() and not body.isupper()
            words[n] = before + (once.capitalize() if capital else once) + after
    return " ".join(words)


def _better(line: str, put: str) -> bool:
    """The other way of writing leaves fewer words that nobody knows, and hardly any."""
    from debilgi.language.run_together import apart

    was = sum(1 for t in line.split() if _odd(t) or len(_parts(t)[1]) == 1)
    left = [t for t in put.split() if _odd(t)]
    return len(left) < max(was, 1) and (len(left) * 3 <= len(put.split()) or apart(put) != put)


def meant(line: str) -> Iterator[tuple[float, str]]:
    """The line with each slip put right, the likeliest first."""
    if len(line) > 200 or re.search(r"[A-Za-z@/\d]", line):
        return
    pieces = re.split(r"([а-яё]+)", line, flags=re.I)
    # (a capital, at the beginning too: sooner a name)
    odd = [i for i, w in enumerate(pieces) if i % 2 and not w[:1].isupper() and not _known(w)]
    words = sum(1 for i in range(1, len(pieces), 2))
    if not odd or len(odd) >= words:
        return  # (words that nobody knows are sooner new than wrong)
    ways = [_meant(pieces[i].casefold()) for i in odd]
    if any(not way or way[0][0] < _SURE or re.search(r"(.)\1\1", pieces[i])
           for i, way in zip(odd, ways, strict=True)):
        return
    lines = []
    for some in itertools.islice(itertools.product(*ways), 200):
        put = list(pieces)
        for i, (_, word) in zip(odd, some, strict=True):
            put[i] = word.capitalize() if pieces[i][0].isupper() else word
        lines.append((sum(s for s, _ in some), "".join(put)))
    yield from sorted(lines, reverse=True)[:60]


@lru_cache(maxsize=1024)
def _likeliest(line: str) -> tuple[tuple[float, str], ...]:
    """Of the many ways to put a line right, those whose words go together by their forms: the
    signs are weighed as in a line with no slip (``loose_reading``), before any of them is read."""
    from debilgi.language.loose_reading import holds_together

    ways = [(s + holds_together(put), put) for s, put in meant(line)]
    return tuple(sorted(ways, reverse=True)[:_LINES])


def read_right(line: str, understood) -> tuple:
    """What the line tells with its slips put right, where that is clear: of the lines that tell
    something the likeliest, when no other thing told is about as likely."""
    from debilgi.language.semantic_graph import proposition_key

    told: list = []
    for n, (score, put) in enumerate(lines := _likeliest(line)):
        if (told[0][0] if told else lines[0][0] if n else score) - score > _CLEAR:
            break
        if found := understood(put):
            told.append((score, found))
    if not told or any({proposition_key(t) for t in other} != {
            proposition_key(t) for t in told[0][1]} for _, other in told[1:]):
        return ()  # (as likely it says another thing)
    return told[0][1]


def _slips(one: str, other: str) -> int:
    """How many letters were lost, added, changed or swapped between two words."""
    before2: list[int] = []
    before = list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        now = [i]
        for j, b in enumerate(other, 1):
            now.append(min(before[j] + 1, now[-1] + 1, before[j - 1] + (a != b)))
            if i > 1 and j > 1 and a == other[j - 2] and one[i - 2] == b:
                now[-1] = min(now[-1], before2[j - 2] + 1)
        before2, before = before, now
    return before[-1]


def as_asked(question: ClauseThought, told: ClauseThought) -> ClauseThought:
    """What was told, with each word nobody knows taken for the word of the question that it is a
    slip away from, if there is one, and then the other such words for what they were likeliest
    meant to be. As it was told, where no word of it is one of the question's."""
    asked = {w.lemma.replace("ё", "е"): w for w in _lexemes(question)}
    found = False

    def as_one(word):
        nonlocal found
        lemma = word.lemma.replace("ё", "е")
        if lemma in asked or len(lemma) < 3 or _known(word.surface) or " " in lemma or (
                word.surface[:1].isupper()):
            return word
        near_ones = [w for key, w in asked.items() if len(key) > 3 and _slips(lemma, key) <= (
            2 if len(key) > 6 else 1)]
        if len(near_ones) != 1:
            return word
        found = True
        return replace(word, lemma=near_ones[0].lemma, surface=near_ones[0].lemma)

    def as_meant(word):
        if not _WORD.fullmatch(word.surface) or word.surface[:1].isupper() or _known(word.surface):
            return word
        ways = _meant(word.surface.casefold())
        if not ways or len(ways) > 1 and ways[0][0] - ways[1][0] < _CLEAR:
            return word
        best = DEFAULT_MORPHOLOGY.best(ways[0][1])
        return word if best is None or best.part_of_speech != word.part_of_speech else replace(
            word, lemma=best.lemma, surface=ways[0][1])

    put = _with_words(told, as_one)
    return _with_words(put, as_meant) if found else told


def _lexemes(thought: ClauseThought) -> Iterator:
    yield thought.predicate
    for d in thought.dependencies:
        yield d.argument.head
        yield from d.argument.modifiers
        yield from d.argument.postmodifiers


def _with_words(thought: ClauseThought, change) -> ClauseThought:
    return replace(thought, predicate=change(thought.predicate), dependencies=tuple(
        replace(d, argument=replace(
            d.argument, head=change(d.argument.head),
            modifiers=tuple(map(change, d.argument.modifiers)),
            postmodifiers=tuple(map(change, d.argument.postmodifiers))))
        for d in thought.dependencies))


# --- laughter ------------------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def laughter(word: str) -> bool:
    """«вхахахазазх», «wkwkwk», «пхпхпх»: a few letters over and over, and no word anyone knows.
    One word said over and over («дадада») is that word."""
    word = word.casefold()
    if len(word) < 5 or not word.isalpha() or not 2 <= len(set(word)) <= 4 or (
            len(word) < 2 * len(set(word)) or re.search(r"(.)\1\1", word) or _known(word)):
        return False
    pairs = [word[i:i + 2] for i in range(len(word) - 1)]
    if len(set(pairs)) > 0.75 * len(pairs):
        return False
    units = {word[i:i + n] for n in (2, 3) for i in (0, 1) if len(
        word[i:]) >= 2 * n and word[i:].startswith(word[i:i + n] * 2)}
    return not any((best := DEFAULT_MORPHOLOGY.best(u)) is not None and DEFAULT_MORPHOLOGY.knows(
        u) and best.part_of_speech not in {"interjection", None} for u in units)


# --- names written with signs --------------------------------------------------------------------

_NAME = re.compile(r"(?<![\w@/.:#<])(?=[\w@$!|]*[A-Za-z])(?=\w*[@$!|]\w)[A-Za-z0-9_@$!|]{3,}"
                   r"(?![\w@/:.]*\w)")


def names_as_words(line: str) -> tuple[str, dict[str, str]]:
    """(the line with each such name in letters only, how each was written)"""
    written: dict[str, str] = {}

    def one(m: re.Match) -> str:
        said = "".join(ch if ch.isalnum() or ch == "_" else _STANDS_IN[ord(ch) % len(_STANDS_IN)]
                       for ch in m[0])
        written[said.casefold()] = m[0]
        return said

    return _NAME.sub(one, line), written


_STANDS_IN = "aeiou"
