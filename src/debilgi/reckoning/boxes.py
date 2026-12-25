"""Things that have a height (``DEBILGI_THOUGHT_SCENE``): how much a box holds, whether a thing
goes into it, how high the top of what stands on what is.

A box is small cubes in layers. Which word is for which count of them is seen in a lesson of drawn
layers (``DEBILGI_BOXES_LESSON``), and how the cubes come from the sides no one tells: the agent
piles small boxes of its own, counts, and tries the way it finds on boxes it was not made from
(``rows.short_way``). What to hold against what for a thing to go in, and what to do with heights
for a question of them, is what fits all that was shown in the lesson; where two ways that fit
part, there is no answer.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning.heaps import Tree
from debilgi.reckoning.rows import GUESS, TRY, short_way

ENV_LESSON = "DEBILGI_BOXES_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_BACK = 12
SIDES = ("long", "wide", "high")
Sizes = dict[str, Fraction]  # by the word that names the side («длина»), in the smallest measure
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+")

COUNTS: dict[str, Callable[[frozenset], int]] = {
    "cubes": len,
    **{side: lambda f, i=i: max(c[i] for c in f) + 1 for i, side in enumerate(SIDES)},
}


def box(long: int, wide: int, high: int) -> frozenset[tuple[int, int, int]]:
    return frozenset(product(range(long), range(wide), range(high)))


@lru_cache(maxsize=4)
def short_way_to(count: str) -> Tree | None:
    """The way from the three sides to a count, found on boxes the agent piles itself."""
    boxes = [(3, 1, 2), (5, 2, 2), (4, 4, 3), (7, 3, 1), (6, 1, 5), (9, 5, 4), (8, 7, 2),
             (11, 2, 6), (10, 6, 3)]
    assert len(boxes) == GUESS + TRY
    way, _ = short_way(lambda n: (dict(zip(SIDES, boxes[n - 1], strict=True)),
                                  COUNTS[count](box(*boxes[n - 1]))),
                       {"long": 13, "wide": 8, "high": 7})
    return way


# --- what could tell whether it goes in; which of them does is seen in the lesson


def _by_name(thing: Sizes, room: Sizes) -> bool | None:
    both = thing.keys() & room.keys()
    return all(thing[s] <= room[s] for s in both) if both else None


def _turned_any_way(thing: Sizes, room: Sizes) -> bool | None:
    if thing.keys() != room.keys():
        return None
    return all(a <= b for a, b in zip(sorted(thing.values()), sorted(room.values()), strict=True))


def _by_all(way) -> Callable[[Sizes, Sizes], bool | None]:
    def fits(thing: Sizes, room: Sizes) -> bool | None:
        return way(thing.values()) <= way(room.values()) if thing.keys() == room.keys() else None
    return fits


def _much(sides: Iterable[Fraction]) -> Fraction:
    whole = Fraction(1)
    for side in sides:
        whole *= side
    return whole


_FITS = {"by name": _by_name, "turned": _turned_any_way, "longest": _by_all(max),
         "shortest": _by_all(min), "in all": _by_all(_much)}

# --- what could be done with the heights of what is named
_DONE: dict[str, Callable[[list[Fraction], list[Fraction]], Fraction | None]] = {
    # (the heights of the named, the heights of where each stands)
    "itself": lambda own, under: own[0] if len(own) == 1 else None,
    "under": lambda own, under: under[0] if len(own) == 1 else None,
    "top": lambda own, under: own[0] + under[0] if len(own) == 1 else None,
    "together": lambda own, under: sum(own) if len(own) > 1 else None,
    "between": lambda own, under: abs(own[0] - own[1]) if len(own) == 2 else None,
}


@dataclass
class Lesson:
    counts: dict[str, str] = field(default_factory=dict)  # a word → what it counts
    all_sides: frozenset[str] = frozenset()  # said once for the three of them («диаметр»)
    ways: tuple[str, ...] = ()  # of telling whether it goes in, those that fit all shown
    goes: frozenset[str] = frozenset()  # the doings of going in
    asks: tuple[tuple[frozenset[str], frozenset[str]], ...] = ()  # words → what is done
    more: dict[str, tuple[str, bool]] = field(default_factory=dict)  # «ниже» → its side, less


def _lemma(word: str) -> str:
    from debilgi.reckoning.measures import lemma

    return lemma(word)[0]


def _is_noun(word: str) -> bool:
    from debilgi.reckoning.measures import is_measure, names

    return not is_measure(word) and any(not n.startswith("~") for n in names(word)) and (
        _lemma(word) in names(word))


def _may_name(word: str) -> str | None:
    """«Пень |высотой| 30 см»: right before its size it is a thing, whatever else it may be."""
    from debilgi.reckoning.measures import is_measure, lemma, names

    return None if is_measure(word) or lemma(word)[1] == "preposition" else min(
        (n for n in names(word) if not n.startswith("~")), default=None)


@dataclass(frozen=True)
class _Told:
    sizes: dict[str, Sizes]
    on: dict[str, str]  # a thing → what it stands on


def _told(lines: Iterable[str], known: Lesson) -> _Told:
    """The sizes told of each thing, each in the smallest measure there is."""
    from debilgi.reckoning.measures import ladder_of

    units, sizes, on = ladder_of(), defaultdict(dict), {}
    for line in lines:
        for sentence in re.split(r"[.!;](?!\d)", line):
            if "?" in sentence:
                continue
            words = _TOKEN.findall(sentence)
            lemmas = [_lemma(w) if not w[0].isdigit() else w for w in words]
            sides = [i for i, w in enumerate(lemmas) if w in known.counts or w in known.all_sides]
            if not sides:
                continue
            things = [i for i, w in enumerate(words) if w[0].isalpha() and i not in sides
                      and (_is_noun(w) or i + 1 in sides and _may_name(w))]
            before = [i for i in things if i < sides[0]]
            if not things:
                continue
            at = before[-1] if before else things[0]
            thing = lemmas[at] if _is_noun(words[at]) else _may_name(words[at])
            for i in sides:
                n = next((j for j in (i + 1, i + 2, i + 3) if j < len(words)
                          and words[j][0].isdigit()), None)
                if n is None or n + 1 >= len(words) or known.counts.get(lemmas[i]) == "cubes" or (
                        in_one := units.goes(words[n + 1], "миллиметр")) is None:
                    break
                much = Fraction(words[n].replace(",", ".")) * in_one
                for side in SIDES if lemmas[i] in known.all_sides else (known.counts[lemmas[i]],):
                    sizes[thing][side] = much
            under = [lemmas[i] for i in before[:-1] if i and words[i - 1].casefold() == "на"]
            if under:
                on[thing] = under[-1]
    return _Told(dict(sizes), on)


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "boxes.txt"


def lesson() -> Lesson | None:
    path = lesson_path()
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    known, fits, whole = Lesson(), {}, defaultdict(list)
    shown = {"влезет": [], "высоты": []}
    text = "\n".join(line for line in path.read_text("utf-8").splitlines()
                     if not line.startswith("# "))
    for block in text.split("@ ")[1:]:
        head, *rows = [row for row in block.splitlines() if row.strip()]
        if head.strip() in shown:
            shown[head.strip()] += [tuple(p.strip() for p in row.split("|")) for row in rows]
            continue
        drawn = [row for row in rows if set(row) <= {"#", " ", "-"}]
        layers = "\n".join(drawn).split("\n-\n")
        piled = frozenset((x, y, z) for z, layer in enumerate(layers) for y, row in enumerate(
            layer.splitlines()) for x, c in enumerate(row) if c == "#")
        for word, number in (row.split() for row in rows[len(drawn):]):
            told = {n for n, count in COUNTS.items() if count(piled) == int(number)}
            fits[word] = fits.get(word, set(COUNTS)) & told
            whole[word].append(told)
    known.all_sides = frozenset(w for w, of in whole.items() if all(set(SIDES) <= t for t in of))
    known.counts = {w: min(names, key=list(COUNTS).index) for w, names in fits.items()
                    if names and w not in known.all_sides}
    ways, goes = set(_FITS), []
    for story, asked, answer in shown["влезет"]:
        told = _told([story], known)
        thing, room = _two(asked, told)
        ways = {w for w in ways if _FITS[w](told.sizes[thing], told.sizes[room]) in (
            None, answer == "да")}
        goes += [_doing(asked)]
    known.ways, known.goes = tuple(sorted(ways)), frozenset(goes)
    asks: dict[frozenset, list] = defaultdict(list)
    for story, asked, answer in shown["высоты"]:
        told = _told([story], known)
        words, named = _words(asked, told)
        if answer[0].isdigit():
            goal = Fraction(answer) * 10
            asks[words].append({n for n, got in _worked(named, told).items() if got == goal})
        else:
            for word in _TOKEN.findall(asked):
                for side in SIDES:
                    each = {t: told.sizes[t].get(side) for t in named}
                    if None not in each.values() and word.casefold() not in named and (
                            _is_compared(word)):
                        known.more[word.casefold()] = side, each[answer] == max(each.values())
    known.asks = tuple((words, frozenset.intersection(*map(frozenset, each)))
                       for words, each in asks.items())
    return known


def _is_compared(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any("COMP" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold()))


def _doing(asked: str) -> str | None:
    from debilgi.reckoning.measures import is_measure, lemma

    return next((lemma(w)[0] for w in _TOKEN.findall(asked) if lemma(w)[1] == "verb"
                 and not is_measure(w)), None)


def _is(word: str, told: _Told) -> str:
    """The thing a word names: «куба» is of «куб» where a cube was told of."""
    from debilgi.reckoning.measures import names

    own = _lemma(word)
    return own if own in told.sizes else next(
        (n for n in sorted(names(word)) if n in told.sizes), own)


def _named(asked: str, told: _Told) -> list[str]:
    """The things a question is of; asked of «them», all that sizes were told of."""
    said = [_is(w, told) for w in _TOKEN.findall(asked)]
    if not (named := list(dict.fromkeys(w for w in said if w in told.sizes))) and "они" in said:
        return list(told.sizes)
    return named


def _two(asked: str, told: _Told) -> tuple[str, str]:
    """What is to go in, and where: it is asked with «в», «через» before it."""
    from debilgi.reckoning.measures import lemma

    words = _TOKEN.findall(asked)
    named = _named(asked, told)
    if len(named) != 2:
        return "", ""
    into = next((t for t in named for i, w in enumerate(words) if i and _is(w, told) == t and lemma(
        words[i - 1])[1] == "preposition"), "")
    return (next((t for t in named if t != into), ""), into) if into else ("", "")


def _words(asked: str, told: _Told) -> tuple[frozenset[str], list[str]]:
    from debilgi.reckoning.measures import is_measure

    named = _named(asked, told)
    said = [_is(w, told) for w in _TOKEN.findall(asked) if not is_measure(w)]
    return frozenset(w for w in said if w not in named), named


def _worked(named: Sequence[str], told: _Told) -> dict[str, Fraction]:
    own = [told.sizes[t].get("high") for t in named]
    under = [_top(told.on[t], told) if t in told.on else Fraction(0) for t in named]
    if not own or None in own:
        return {}
    return {name: got for name, do in _DONE.items() if None not in under
            and (got := do(own, under)) is not None}


def _top(thing: str, told: _Told, depth: int = 0) -> Fraction | None:
    own = told.sizes.get(thing, {}).get("high")
    if own is None or depth > _BACK:
        return None
    if thing not in told.on:
        return own
    under = _top(told.on[thing], told, depth + 1)
    return None if under is None else own + under


def _said(much: Fraction, asked: str, lines: Sequence[str]) -> str | None:
    """In the measure asked for, or the smallest one that was told."""
    from debilgi.reckoning.measures import is_measure, ladder_of, so_many

    units = ladder_of()
    lengths = [(per, w) for line in lines for w in _TOKEN.findall(line) if is_measure(w)
               and (per := units.goes(w, "миллиметр")) is not None]
    wanted = [w for w in _TOKEN.findall(asked) if is_measure(w) and units.goes(
        w, "миллиметр") is not None]
    if not lengths:
        return None
    unit = wanted[0] if wanted else min(lengths)[1]
    return so_many(much / units.goes(unit, "миллиметр"), unit)


def _holds(asked: str, told: _Told, known: Lesson, lines: Sequence[str]) -> str | None:
    """«Какой объём коробки?», «Сколько литров влезет?», «Сколько кубиков со стороной 2 см?»."""
    from debilgi.reckoning.measures import is_measure, ladder_of, so_many

    words = _TOKEN.findall(asked)
    lemmas = [_lemma(w) for w in words]
    here = _told([asked.replace("?", "")], known)
    named = [t for t in _named(asked, told) if t not in here.sizes]
    if len(named) != 1 or (way := short_way_to("cubes")) is None:
        return None
    sizes = told.sizes[named[0]]
    much = any(known.counts.get(w) == "cubes" for w in lemmas) and not here.sizes
    if set(sizes) != set(SIDES):
        return _lacks(named[0], sizes, known) if much and len(sizes) > 1 else None
    if much:
        units = ladder_of()
        least = min((per, w) for line in lines for w in _TOKEN.findall(line) if is_measure(w)
                    and (per := units.goes(w, "миллиметр")) is not None)[0]
        given = {s: sizes[s] / least for s in SIDES}
        word = words[next(i for i, w in enumerate(lemmas) if known.counts.get(w) == "cubes")]
        return f"{word.capitalize()} = {_signs(given)} = {_plain(way({**given, '1': 1, '2': 2}))}."
    if "сколько" not in lemmas or _doing(asked) not in known.goes:
        return None
    if len(here.sizes) == 1:
        (small,) = here.sizes.values()
        if set(small) == set(SIDES) and len(set(small.values())) == 1:
            rows = [Fraction(sizes[s] // small[s]) for s in SIDES]
            return f"{' * '.join(map(_plain, rows))} = {_plain(_much(rows))}."
        return None
    liquid = next((w for w in words if is_measure(w)), None)
    if liquid is None or (cube := _cube_of(liquid)) is None:
        return None
    return f"{so_many(_much(sizes[s] for s in SIDES) * cube, liquid)}."


def _lacks(thing: str, sizes: Sizes, known: Lesson) -> str:
    """«Я не знаю, какая у комнаты высота.»: which side was not told, and so no count of cubes."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    side = next(s for s in SIDES if s not in sizes)
    word = next(w for w, of in known.counts.items() if of == side)
    gender = DEFAULT_MORPHOLOGY.best(word).gender or "feminine"
    which = DEFAULT_MORPHOLOGY.inflect("какой", case="nominative", number="singular", gender=gender)
    whose = DEFAULT_MORPHOLOGY.inflect(thing, case="genitive", number="singular") or thing
    return f"Я не знаю, {which} у {whose} {word}."


def _cube_of(unit: str) -> Fraction | None:
    """How much of it goes into the smallest cube: seen from the cube the developers told of."""
    from debilgi.reckoning.measures import _lines, ladder_of

    units = ladder_of()
    for line in _lines(_ROOT / "books" / "measured" / "boxes.txt"):
        found = re.findall(r"(\d+) ([^\W\d_]+)", line)
        if len(found) == 2:
            (side, length), (many, of) = found
            per, big = units.goes(length, "миллиметр"), units.goes(of, unit)
            if per is not None and big is not None:
                return int(many) * big / (int(side) * per) ** 3
    return None


def _plain(number: Fraction) -> str:
    from debilgi.reckoning.shares import told

    return told(Fraction(number))


def _signs(given: Sizes) -> str:
    from debilgi.reckoning.grid import _signs as signs

    return signs(short_way_to("cubes"), {s: _plain(n) for s, n in given.items()})


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    """What is asked of the sizes told, or nothing where it does not follow."""
    if "?" not in asked and not re.search(r"\d", asked) or (known := lesson()) is None:
        return None
    parts = re.split(r"(?<=[.!])\s+", asked)
    line, lines = parts[-1], [*before[-_BACK:], *parts[:-1]]
    if "?" not in line:
        return None
    told = _told(lines, known)
    if not told.sizes or not (named := _named(line, told)):
        return None
    if (much := _holds(line, told, known, lines)) is not None:
        return much
    if _doing(line) in known.goes and "сколько" not in line.casefold():
        thing, room = _two(line, told)
        if not thing:
            return None
        said = {got for w in known.ways if (got := _FITS[w](
            told.sizes[thing], told.sizes[room])) is not None}
        if len(said) != 1:
            return None
        words = line.rstrip("? ").split()
        if not said.pop():
            at = next(i for i, w in enumerate(words) if _lemma(w) == _doing(line))
            words.insert(at, "не")
        return " ".join(words) + "."
    words, _ = _words(line, told)
    if len(named) == 2 and (more := next((known.more[w] for w in map(
            str.casefold, _TOKEN.findall(line)) if w in known.more), None)) and (
                words & {"или"}):
        side, large = more
        each = {t: told.sizes[t].get(side) for t in named}
        if None in each.values() or len(set(each.values())) == 1:
            return None
        who = (max if large else min)(each, key=each.get)
        word = next(w for w in _TOKEN.findall(line) if w.casefold() in known.more)
        return f"{who.capitalize()} {word.casefold()}."
    does = next((does for shown, does in known.asks if shown == words), None)
    if not does:
        return None
    got = {much for name, much in _worked(named, told).items() if name in does}
    return None if len(got) != 1 or (said := _said(got.pop(), line, lines)) is None else (
        f"{said}.")


__all__ = ["answered", "box", "lesson", "short_way_to"]
