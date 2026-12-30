"""A plane of cells to think on (``DEBILGI_THOUGHT_SCENE``): how big a thing is, and where one comes
by going.

A room is drawn as cells, and what is asked of it is counted on the drawing. Which word is for
which count («площадь»: the cells, «периметр»: the sides with nothing beyond them) is seen in a
lesson of drawings (``DEBILGI_GRID_LESSON``). No formula is told: the agent draws small rooms of its
own, counts, looks for a short way from the sides to the count and tries it on rooms it was not
made from (``rows.short_way``); then the way does for a room too big to draw. Asked the other way
round («площадь 12, длина 4, какая ширина?») it looks which room fits.

Directions are cells of a drawn map; what is to the left of someone turns with them. Steps are
added up, so there and back is where it began.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning.heaps import Tree
from debilgi.reckoning.rows import GUESS, TRY, short_way

ENV_LESSON = "DEBILGI_GRID_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_BACK = 12  # so many lines before are looked at
_LARGE = 400  # no longer side is tried when a room is looked for by its counts
_NEAR = 0.6
Cell = tuple[int, int]
Figure = frozenset[Cell]
_TOKEN = re.compile(r"\d+|[^\W\d_]+|[×*?.!,]")


def rectangle(long: int, short: int) -> Figure:
    return frozenset((x, y) for x in range(long) for y in range(short))


def _sides(figure: Figure) -> list[int]:
    return sorted(max(c[i] for c in figure) - min(c[i] for c in figure) + 1 for i in (0, 1))


# what there is to count on any drawing
COUNTS: dict[str, Callable[[Figure], int]] = {
    "cells": len,
    "borders": lambda f: sum((x + dx, y + dy) not in f for x, y in f
                             for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))),
    "long": lambda f: _sides(f)[1],
    "short": lambda f: _sides(f)[0],
}


def _turned(cell: Cell, quarters: int) -> Cell:
    x, y = cell
    for _ in range(quarters % 4):
        x, y = -y, x
    return x, y


@dataclass
class Lesson:
    counts: dict[str, str] = field(default_factory=dict)  # a word → what it counts
    square: frozenset[str] = frozenset()  # words said only where the sides are the same
    way: dict[str, Cell] = field(default_factory=dict)  # a direction on the map → its cell
    name: dict[Cell, str] = field(default_factory=dict)
    beside: dict[str, Cell] = field(default_factory=dict)  # «слева», for one who looks at ``at``
    at: Cell = (0, 1)
    between: frozenset[str] = frozenset()  # what stands between two sides told together
    # what tells where one looks, all its words: «смотрит», «стоит лицом» (one who only stands
    # somewhere looks nowhere yet)
    looks: frozenset[frozenset[str]] = frozenset()
    turns: tuple[tuple[frozenset[str], int], ...] = ()  # «развернулся»: so many quarters round
    onward: frozenset[str] = frozenset()  # («потом», «ещё»: words that leave the way as it was)
    asks: tuple[tuple[frozenset[str], str], ...] = ()

    def seen_from(self, word: str, facing: Cell) -> Cell:
        """Where «слева» is for one who looks so."""
        turn = next(q for q in range(4) if _turned(self.at, q) == facing)
        return _turned(self.beside[word], turn)


def _lemma(word: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    read = DEFAULT_MORPHOLOGY.best(word.casefold())
    return word.casefold() if read is None else read.lemma


def _map(rows: list[str]) -> dict[str, Cell]:
    table = [row.split() for row in rows]
    middle = len(table) // 2, len(table[0]) // 2
    return {word.casefold(): (x - middle[1], middle[0] - y) for y, row in enumerate(table)
            for x, cell in enumerate(row) if cell != "." for word in cell.split("/")}


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "grid.txt"


def lesson() -> Lesson | None:
    path = lesson_path()
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    known = Lesson()
    fits: dict[str, set[str]] = {}
    told_of: dict[str, list[bool]] = defaultdict(list)
    squares: list[bool] = []
    asks, between, looks = [], set(), set()
    text = "\n".join(line for line in path.read_text("utf-8").splitlines()
                     if not line.startswith("#") or set(line.strip()) == {"#"})
    for block in text.split("@ ")[1:]:
        head, *rows = [row for row in block.splitlines() if row.strip()]
        kind, *about = head.split()
        if kind == "карта":
            known.way = _map(rows)
            for word, cell in known.way.items():
                known.name.setdefault(cell, word)
        elif kind == "лицом":
            known.beside, known.at = _map(rows), known.way[about[0]]
        elif kind == "фигура":
            drawn = [row for row in rows if set(row) <= {"#", " "}]
            figure = frozenset((x, y) for y, row in enumerate(drawn)
                               for x, c in enumerate(row) if c == "#")
            sides = _sides(figure)
            squares.append(sides[0] == sides[1])
            for row in rows[len(drawn):]:
                word, *number = row.split()
                told_of[word].append(squares[-1])
                if number:
                    fits[word] = fits.get(word, set(COUNTS)) & {
                        name for name, count in COUNTS.items() if count(figure) == int(number[0])}
        elif kind == "размеры":
            between |= {_lemma(b) for row in rows
                        for b in re.findall(r"\d\s*([^\s\d]+)\s*\d", row)}
        elif kind == "взгляд":
            looks |= {frozenset(_lemmas(row)[1:]) - set(known.way) for row in rows}
        elif kind == "поворот":
            known.turns += tuple((frozenset(_lemmas(said)[1:]), next(
                q for q in range(4) if _turned((0, 1), q) == known.way[to.strip()]))
                for said, to in (r.split("|") for r in rows))
        elif kind == "дальше":
            heard = [_lemmas(row) for row in rows]
            known.onward = frozenset(w for row in heard for w in row) - frozenset(heard[0])
        elif kind == "спросили":
            asks += [(frozenset(_lemmas(q)), what) for q, what in (r.split("|") for r in rows)]
    known.counts = {word: min(names, key=list(COUNTS).index) for word, names in fits.items()
                    if names}
    # (a word told of no figure but squares, though others were shown: it says they are square)
    known.square = frozenset(w for w, of in told_of.items() if all(of) and not all(squares))
    known.between = frozenset(between)
    known.looks = frozenset(frozenset(w for w in one if _is_doing(w) or _is_thing(w))
                            for one in looks)
    name = frozenset.intersection(*(words for words, _ in asks)) if asks else frozenset()
    known.asks = tuple((words - name, what) for words, what in asks)
    return known


def _is_doing(lemma: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    read = DEFAULT_MORPHOLOGY.best(lemma)
    return read is not None and read.part_of_speech == "verb"


def _lemmas(line: str, names: Iterable[str] = ()) -> list[str]:
    """The words of a line; one that may be a form of a thing already named is that thing («Ромы»
    is of «Рома» too, not only of «ром»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = re.findall(r"[^\W\d_]+", line)
    return [next((n for n in names if any(
        r.lemma == n for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold()))), _lemma(w))
        for w in words]


# --- how big it is


@lru_cache(maxsize=16)
def short_way_to(count: str) -> Tree | None:
    """The way from the two sides to a count, found on rooms the agent draws and counts itself."""
    rooms = [(3, 1), (5, 2), (4, 4), (7, 3), (6, 1), (9, 5), (8, 7), (11, 2), (10, 6)]

    def by_hand(n: int) -> tuple[dict[str, int], int]:
        long, short = rooms[n - 1]
        return {"long": long, "short": short}, COUNTS[count](rectangle(long, short))

    assert len(rooms) == GUESS + TRY
    way, _ = short_way(by_hand, {"long": 13, "short": 8})
    return way


def counted(count: str, long: int, short: int) -> int | None:
    way = short_way_to(count)
    return COUNTS[count](rectangle(long, short)) if way is None else way(
        {"long": long, "short": short, "1": 1, "2": 2})


def _signs(tree: Tree, given: dict[str, int], inside: str = "") -> str:
    if tree.way is None:
        return str(given.get(tree.name, tree.name))
    from debilgi.reckoning.rows import _kind

    sign = _kind(tree.way)
    said = f"{_signs(tree.left, given, sign)} {sign} {_signs(tree.right, given, sign)}"
    return f"({said})" if inside in {"*", "/"} and sign in {"+", "-"} else said


def _sizes(lines: Iterable[str], known: Lesson) -> tuple[dict[str, int], bool]:
    """The counts told of a thing, and whether it was told to be square."""
    told, square = {}, False
    for line in lines:
        for sentence in re.split(r"[.!;](?!\d)", line):
            tokens = _TOKEN.findall(sentence)
            lemmas = [_lemma(t) for t in tokens]
            words = [w for w in lemmas if w in known.counts]
            numbers = [int(t) for t in tokens if t.isdigit()]
            square = square or bool(known.square & set(lemmas))
            if words and len(words) == len(numbers):
                told |= {known.counts[w]: n for w, n in zip(words, numbers, strict=True)}
                square = square or bool(known.square & set(words))
            elif not words and len(numbers) == 2 and any(
                    a.isdigit() and b in known.between and c.isdigit()
                    for a, b, c in zip(tokens, lemmas[1:], tokens[2:], strict=False)):
                told |= {"long": max(numbers), "short": min(numbers)}
    if square and (side := told.get("long", told.get("short"))) is not None:
        told |= {"long": side, "short": side}
    return told, square


def _how_big(asked: str, before: Sequence[str], known: Lesson) -> str | None:
    lemmas = _lemmas(asked)
    wanted = [w for w in lemmas if w in known.counts]
    if len(wanted) != 1 or "?" not in asked and not re.search(r"\d", asked):
        return None
    told_here = re.split(r"(?<=[.!])\s+", asked)
    things = {w for w in lemmas if w not in known.counts and _is_thing(w)}
    lines = [b for b in before[-_BACK:] if not things or things & set(_lemmas(b))
             or set(_lemmas(b)) & set(known.counts)]
    told, square = _sizes([*lines, *told_here[:-1]], known)
    count, word = known.counts[wanted[0]], wanted[0]
    if not told:
        # (a number beside the very count that is asked for is of something else)
        told = {name: n for name, n in _sizes([asked], known)[0].items() if name != count}
    if not told:
        return None
    if count in told:
        return f"{word.capitalize()} = {told[count]}."
    if {"long", "short"} <= set(told):
        given = {"long": told["long"], "short": told["short"]}
        whole, way = counted(count, **given), short_way_to(count)
        return None if whole is None else (
            f"{word.capitalize()} = {_signs(way, given)} = {whole}." if way and way.way
            else f"{word.capitalize()} = {whole}.")
    rooms = [(a, b) for a in range(1, _LARGE) for b in (
        range(1, a + 1) if not square else (a,)) if all(
            {"long": a, "short": b}.get(name, None if name in {"long", "short"} else counted(
                name, a, b)) == n for name, n in told.items())]
    found = {{"long": a, "short": b}.get(count) or counted(count, a, b) for a, b in rooms}
    return f"{word.capitalize()} = {next(iter(found))}." if len(found) == 1 else None


def _is_thing(lemma: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    read = DEFAULT_MORPHOLOGY.best(lemma)
    return read is not None and read.part_of_speech == "noun"


# --- where one comes


@dataclass
class _Goer:
    said: str  # as the name was written
    at: Cell = (0, 0)
    gone: int = 0
    unit: str = ""
    facing: Cell | None = None
    going: Cell | None = None  # the way it last went: turned from that, where no look was told
    moved: bool = False
    lost: bool = False  # it went somewhere, and how far was not told
    doings: frozenset[str] = frozenset()  # («пройти»: what its going was called)


def _looks(words: Iterable[str], known: Lesson) -> frozenset[str]:
    """The words of a line that tell where one looks, where it has them all."""
    said = set(words)
    return max((q for q in known.looks if q <= said), key=len, default=frozenset())


def _steps_told(sentence: str, known: Lesson) -> list[str]:
    """«Прошёл 3 км, потом повернул налево и прошёл 2 км»: one doing after another, each told
    apart. «Реку, которая течёт…» stays whole: that begins no doing of his."""
    out = [""]
    for part in re.split(r"(,\s+|\s+и\s+)", sentence):
        words = _lemmas(part)
        first = next((w for w in words if w not in known.onward and w != "не"), None)
        if first and _is_doing(first) and any(map(_is_doing, _lemmas(out[-1]))):
            out.append(part)
        else:
            out[-1] += part
    return out


def _under_condition(tokens: Iterable[str]) -> bool:
    # The legacy text intake does not retain a conditional's scope. Reject the whole
    # sentence before splitting coordinated steps; a conditional cannot become a walk.
    return bool({"если", "бы", "б"} & {t.casefold() for t in tokens})


def _held_or_uncertain(sentence: str) -> bool:
    """Do not flatten held/quoted content or a guess into concrete coordinates.

    Use existing language evidence; this legacy path cannot detach the affected
    proposition safely, so unresolved mixed scopes are left uncommitted.
    """
    from debilgi.language.semantic_graph import _EPISTEMIC
    from debilgi.language.structured_utterance import _QUOTE_TOKENS, analyze_structured_utterance

    words = {t.casefold() for t in _TOKEN.findall(sentence)}
    if words & _EPISTEMIC:
        return True
    # The expensive clause reader is only needed where coordination, embedding, or
    # quotation may occur; the ordinary single-clause route stays unchanged.
    if "," not in sentence and not words & {"что"} and not set(sentence) & _QUOTE_TOKENS:
        return False
    structure = analyze_structured_utterance(sentence)
    return any(link.relation == "ccomp" for link in structure.clause_links) or any(
        {"epistemic_scope", "quoted_scope"} & set(clause.unsupported)
        for clause in structure.clauses)


def _negated(tokens: Iterable[str]) -> bool:
    return "не" in {t.casefold() for t in tokens}


def _in_scope(tokens: list[str]) -> bool:
    """Whether no explicit conditional, question or non-actual verb marker was found.

    Mixed scope that this text intake cannot separate is intentionally left unknown.
    This does not assert that its positive component is false.
    """
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if "?" in tokens or _under_condition(tokens):
        return False
    words = [DEFAULT_MORPHOLOGY.best(t.casefold()) for t in tokens if not t.isdigit()]
    return not any(w is not None and {"INFN", "futr", "COND", "impr"} & set(w.grammemes)
                   for w in words)


def _asserted(tokens: list[str]) -> bool:
    """Only affirmative, non-hypothetical observations enter this concrete drawing.

    This is the existing morphology-based text boundary, not a representation of truth:
    a denied or modal assertion may still be kept elsewhere as a thought.
    """
    return not _negated(tokens) and _in_scope(tokens)


def _is_done(tokens: list[str]) -> bool:
    """A length gone, and not one that is wished for, denied, or lies there: «Магазин в 3 км на
    север», «Рома не прошёл 3 км», «Рома хочет пройти 3 км»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    at = next(n for n, t in enumerate(tokens) if t.isdigit())
    if at and (read := DEFAULT_MORPHOLOGY.best(tokens[at - 1].casefold())) is not None and (
            read.part_of_speech == "preposition") and tokens[at - 1].casefold() != "на":
        return False
    return _asserted(tokens)


def _same_kind(unit: str, other: str) -> bool:
    from debilgi.reckoning.measures import ladder_of

    return unit == other or ladder_of().goes(unit, other) is not None


def _in_its_measure(steps: list[int], units: list[str], goer: _Goer) -> list[int] | None:
    """The steps in what it was counted in so far, and all it went in the finer of the two."""
    from debilgi.reckoning.measures import ladder_of

    out = []
    for n, unit in zip(steps, units, strict=True):
        goer.unit = goer.unit or unit
        if unit != goer.unit:
            times = ladder_of().goes(unit, goer.unit)
            if times is None:
                return None
            if times < 1:
                back = int(1 / times)
                goer.at, goer.gone = (goer.at[0] * back, goer.at[1] * back), goer.gone * back
                out = [m * back for m in out]
                goer.unit, times = unit, 1
            n = int(n * times)
        out.append(n)
    return out


def _walked(lines: Iterable[str], known: Lesson) -> dict[str, _Goer]:
    goers: dict[str, _Goer] = {}
    last = None
    for line in lines:
        for sentence in (step for one in re.split(r"(?<=[.!?])\s+", line)
                         if "?" not in one and not _under_condition(_TOKEN.findall(one))
                         and not _held_or_uncertain(one)
                         for step in _steps_told(one, known)):
            tokens = _TOKEN.findall(sentence)
            lemmas = [_lemma(t) for t in tokens]
            who = next((n for n, w in enumerate(lemmas) if _is_thing(w) and w not in known.way
                        and not (n and tokens[n - 1].isdigit())), None)
            last = lemmas[who] if who is not None else last
            if last is None:
                continue
            goer = goers.get(last) or _Goer(tokens[who] if who is not None else last)
            steps = [int(t) for t in tokens if t.isdigit()]
            ways = [w for w in lemmas if w in known.way or w in known.beside]

            def cell(word: str, goer=goer) -> Cell | None:
                ahead = goer.facing or goer.going
                return known.way.get(word) or (ahead and known.seen_from(word, ahead))

            units = [lemmas[n + 1] if n + 1 < len(tokens) else "" for n, t in enumerate(tokens)
                     if t.isdigit()]
            if not _in_scope(tokens):
                continue
            if _negated(tokens):
                # A denied turn is no turn. A later direct denial of the currently
                # recorded facing, however, leaves that facing unsupported.
                if (not steps and len(ways) == 1 and _looks(lemmas, known)
                        and goer.facing is not None and cell(ways[0]) == goer.facing):
                    goer.facing = None
                continue
            if steps and not _is_done(tokens):
                continue
            if len(steps) == 1 and not ways and goer.moved and _same_kind(units[0], goer.unit):
                doing = {w for w in lemmas if _is_doing(w)}
                rest = {w for w in lemmas if w.isalpha()} - {last, *units} - known.onward - doing
                ahead = goer.facing or goer.going
                if len(doing) < 2 and not rest and ahead in known.name:
                    ways = [known.name[ahead]]  # («повернул направо. Прошёл 3 км.»: straight on)
                elif doing & goer.doings:  # («прошёл 3 км к реке»: gone, and it is not known where)
                    goer.lost = True
                    continue
            if steps and len(steps) == len(ways):
                if (steps := _in_its_measure(steps, units, goer)) is None:
                    goer.lost = True
                    continue
                for n, word in zip(steps, ways, strict=True):
                    if (to := cell(word)) is None:
                        goer.lost = True
                        break
                    goer.at = goer.at[0] + n * to[0], goer.at[1] + n * to[1]
                    goer.gone, goer.moved, goer.going = goer.gone + n, True, to
                goer.doings |= {w for w in lemmas if _is_doing(w)}
            elif steps and goer.moved and {w for w in lemmas if _is_doing(w)} & goer.doings:
                goer.lost = True
            elif not steps and len(ways) == 1 and _looks(lemmas, known):
                goer.facing = cell(ways[0])
            elif not steps and not ways and (round_ := next(
                    (q for said, q in known.turns if said <= set(lemmas)), None)) is not None:
                ahead = goer.facing or goer.going
                goer.facing = ahead and _turned(ahead, round_)
            elif not steps and not ways and who == 0 and any(
                    said <= set(lemmas) for said in known.looks):
                goer.facing = goer.going = None  # («Петя повернулся»: and which way is not told)
            else:
                continue
            goers[last] = goer
    return goers


def _count_of(n: int, unit: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    analyzer = DEFAULT_MORPHOLOGY._analyzer
    if not unit or analyzer is None:
        return str(n)
    return f"{n} {analyzer.parse(unit)[0].make_agree_with_number(n).word}"


def _inside(goer: _Goer) -> str:
    """Its name in the middle of a line: «робот», «Даша»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    readings = DEFAULT_MORPHOLOGY.parse_word(goer.said.casefold())
    return goer.said if not readings or any(
        r.is_known and "Name" in r.grammemes for r in readings) else goer.said.casefold()


def _where(goer: _Goer, known: Lesson) -> str:
    x, y = goer.at
    parts = [f"{_count_of(abs(n), goer.unit)} на {known.name[cell]}" for n, cell in (
        (x, (1 if x > 0 else -1, 0)), (y, (0, 1 if y > 0 else -1))) if n]
    return " и ".join(parts)


def _of_going(asked: str, before: Sequence[str], known: Lesson) -> str | None:
    told_here = re.split(r"(?<=[.!])\s+", asked)
    if "?" not in told_here[-1]:
        return None
    goers = _walked([*before[-_BACK:], *told_here[:-1]], known)
    lemmas = _lemmas(told_here[-1], goers)
    who = next((w for w in lemmas if w in goers), None)
    if who is None:
        return None
    goer, words = goers[who], set(lemmas)
    if looks := _looks(words, known):
        if goer.facing is None or goer.facing not in known.name:
            return None
        doing = " ".join(w for w in re.findall(r"[^\W\d_]+", told_here[-1]) if _lemma(w) in looks)
        return f"{goer.said} {doing} на {known.name[goer.facing]}."
    if (side := next((w for w in lemmas if w in known.beside), None)) is not None:
        return _on_which_side(side, goer, lemmas, before, known)
    if not goer.moved or goer.lost:
        return None
    rest = frozenset(words - {who})
    what, near = max(((what, len(rest & q) / len(rest | q)) for q, what in known.asks),
                     key=lambda one: one[1], default=(None, 0))
    if near < _NEAR:
        return None
    if what == "всего":
        return f"{_count_of(goer.gone, goer.unit)}."
    if what == "там же":
        return f"Да, {_inside(goer)} там же." if goer.at == (0, 0) else (
            f"Нет, {_inside(goer)} дальше: {_where(goer, known)}.")
    if goer.at == (0, 0):
        return f"{goer.said} там же, где и начал путь." if what == "где" else (
            f"{_count_of(0, goer.unit)}.")
    if what == "где":
        return f"{goer.said} дальше начала: {_where(goer, known)}."
    # (how far it is across is a formula nobody told and it has not found: the two ways, then)
    return f"{_count_of(max(map(abs, goer.at)), goer.unit)}." if 0 in goer.at else (
        f"{_where(goer, known).capitalize()}.")


def _on_which_side(side: str, goer: _Goer, lemmas: list[str], before: Sequence[str],
                   known: Lesson) -> str | None:
    """«Мяч восточнее Даши.», and she looks south: it is on her left."""
    if goer.facing is None:
        return None
    name = _lemma(goer.said)
    things = [w for w in lemmas if _is_thing(w) and w != name]
    if not things and {"что", "кто"} & set(lemmas):
        return _who_is_there(side, name, goer, before, known)
    told = [s for line in before[-_BACK:] for s in re.split(r"(?<=[.!?])\s+", line)]
    denied = set()
    for line in reversed(told):
        tokens = _TOKEN.findall(line)
        if not _in_scope(tokens) or _held_or_uncertain(line):
            continue
        there = _lemmas(line, (name,))
        way = next((w for w in there if w in known.way), None)
        if way and name in there and things and things[0] in there and there.index(
                things[0]) < there.index(name):
            if _negated(tokens):
                denied.add(known.way[way])
                continue
            if known.way[way] in denied:
                # The latest positive location was itself denied. Do not resurrect
                # an older coordinate or infer an opposite direction from the denial.
                return None
            thing = _inside(_Goer(things[0].capitalize()))
            so = known.seen_from(side, goer.facing) == known.way[way]
            return f"{'Да' if so else 'Нет'}, {thing} {'' if so else 'не '}{side}."
    return None


def _who_is_there(side: str, name: str, goer: _Goer, before: Sequence[str],
                  known: Lesson) -> str | None:
    """«Что слева от Веры?»: all that was told to be on that side of her, the last word on each."""
    where: dict[str, tuple[Cell, str]] = {}
    for line in before[-_BACK:]:
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            words, there = _TOKEN.findall(sentence), _lemmas(sentence, (name,))
            ways = [w for w in there if w in known.way]
            if (len(ways) != 1 or name not in there or not _in_scope(words)
                    or _looks(there, known) or _held_or_uncertain(sentence)):
                continue
            first = next((n for n, w in enumerate(_lemma(w) for w in words) if _is_thing(w)), None)
            if first is not None and _lemma(words[first]) != name:
                thing = _lemma(words[first])
                if _negated(words):
                    if thing in where and where[thing][0] == known.way[ways[0]]:
                        where.pop(thing)
                else:
                    where[thing] = known.way[ways[0]], words[first]
    cell = known.seen_from(side, goer.facing)
    here = [_inside(_Goer(said)) for at, said in where.values() if at == cell]
    if not here:
        return None
    said = here[0] if len(here) == 1 else f"{', '.join(here[:-1])} и {here[-1]}"
    return f"{side.capitalize()} {said}."


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    """What is asked of sizes, or of where one came by going; nothing where it was not told."""
    known = lesson()
    if known is None:
        return None
    return _how_big(asked, before, known) or _of_going(asked, before, known)


__all__ = ["COUNTS", "answered", "counted", "lesson", "rectangle", "short_way_to"]
