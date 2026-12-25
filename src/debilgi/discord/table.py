"""A game played in talk (``DEBILGI_THOUGHT_TABLE``): the mind that plays and the one that talks
are the same one.

Someone calls to a game by its name, says a move, asks «почему?», has had enough. How people say
these things is a lesson (``scripts/offline/lessons/table.txt``), no list in the code; what may be
done in a game its rules tell, and how to play it the mind finds itself (:mod:`debilgi.play.mind`).
What is asked of a move is answered by what the move was found to hang on (:mod:`debilgi.play.why`).

A table is for one person in one place. Nothing of a game becomes a fact about the person.
"""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock

from debilgi.games.boards import Heaps, Rows
from debilgi.games.chess import Chess, square
from debilgi.play.mind import Mind, Thought
from debilgi.play.why import in_words, why

_ROOT = Path(__file__).resolve().parents[3]
LESSON = _ROOT / "scripts" / "offline" / "lessons" / "table.txt"
_NAMED = "<игра>"
_MOST = 64  # so many tables at once
_ASKED_WHY = 200  # thoughts to be sure what a move hangs on: one is waited for in talk
_PIECES = dict(zip("kqrbnp", ("король", "ферзь", "ладья", "слон", "конь", "пешка"), strict=True))
_SIGNS = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟", strict=True))


@dataclass(frozen=True)
class Kind:
    """What talk needs of a game beside its rules: how it looks, and how a move is written."""

    make: Callable[[], object]
    show: Callable[[object, Hashable, int], str]
    goes: Callable[[object, Hashable], str]
    called: Callable[[object, Hashable, Hashable, bool], str] | None
    how: str
    thoughts: int = 1000
    learned: Path | None = None


def _rows(game: Rows, state, _me: int) -> str:
    board = state[0]
    rows = [board[y * game.wide:(y + 1) * game.wide] for y in range(game.high)]
    if game.falls:
        rows.append("".join(str(x + 1) for x in range(game.wide)))
        return "\n".join(" ".join(row) for row in rows)
    return "\n".join(" ".join(mark if mark != "." else str(y * game.wide + x + 1)
                              for x, mark in enumerate(row)) for y, row in enumerate(rows))


def _mark(game: Rows, _state, place, mine: bool) -> str:
    at = f"столбец {place[0] + 1}, ряд {place[1] + 1}" if game.falls else str(
        place[0] + place[1] * game.wide + 1)
    return f"{'моя' if mine else 'твоя'} метка ({at})"


def _board(_game: Chess, state, me: int) -> str:
    rows = [state.board[21 + 10 * row:29 + 10 * row] for row in range(8)]
    order = range(8) if me == 1 else range(7, -1, -1)
    lines = [f"{8 - row} " + " ".join(_SIGNS.get(piece, "·") for piece in (
        rows[row] if me == 1 else rows[row][::-1])) for row in order]
    return "\n".join([*lines, "  " + " ".join("abcdefgh" if me == 1 else "hgfedcba")])


def _piece(_game: Chess, state, at, mine: bool) -> str:
    kind = state.board[at].lower()
    whose = ("моя" if mine else "твоя") if kind in "rp" else "мой" if mine else "твой"
    return f"{whose} {_PIECES[kind]} на {square(at)}"


def _heaps(_game: Heaps, state, _me: int) -> str:
    return "\n".join(f"{i + 1}: {'o' * many or '-'}" for i, many in enumerate(state[0]))


KINDS = {
    "крестики-нолики": Kind(
        Rows, _rows, lambda _g, move: str(move + 1), _mark,
        "Называй клетку числом."),
    "четыре в ряд": Kind(
        lambda: Rows(7, 6, 4, falls=True), _rows, lambda _g, move: str(move + 1), _mark,
        "Называй столбец числом."),
    "шахматы": Kind(
        Chess, _board, lambda _g, m: square(m[0]) + square(m[1]) + m[2], _piece,
        "Ходи так: e2e4.", learned=_ROOT / "scripts" / "offline" / "chess_mind.json.gz"),
    "кучки": Kind(
        lambda: Heaps(3, 4, 5), _heaps, lambda _g, m: f"{m[0] + 1} {m[1]}", None,
        "Бери так: 2 3, то есть из второй кучки три. Кто взял последний, выиграл."),
}


# --- what is said ----------------------------------------------------------------------------

@lru_cache(maxsize=4096)
def _words(line: str) -> tuple[str, ...]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return tuple(r.lemma if (r := DEFAULT_MORPHOLOGY.best(w)) is not None else w
                 for w in re.findall(r"[\w-]+", line.casefold().replace("ё", "е")))


@lru_cache(maxsize=1)
def lesson() -> tuple[dict[tuple[str, ...], str], dict[str, tuple[frozenset[str], ...]]]:
    """(the names of the games → the game, what is meant → the sets of words that say it)"""
    names, said = {}, defaultdict(list)
    for line in LESSON.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            meant, words = line.split("|")
            if meant.startswith("игра "):
                names[_words(words)] = meant.removeprefix("игра ")
            else:
                said[meant].append(frozenset(_words(words.replace(_NAMED, " "))))
    return names, {meant: tuple(ways) for meant, ways in said.items()}


def heard(line: str) -> tuple[str | None, str | None]:
    """(what is meant, of which game): said in just the words of the lesson, or in part of one way
    of saying it and part of another («Ну давай ещё сыграем в шахматы»)."""
    names, ways = lesson()
    words, game = _words(line), None
    for name, meant in sorted(names.items(), key=lambda one: -len(one[0])):
        at = next((i for i in range(len(words) - len(name) + 1)
                   if words[i:i + len(name)] == name), None)
        if at is not None:
            words, game = words[:at] + words[at + len(name):], meant
            break
    rest = frozenset(w for w in words if not _empty(w))
    for meant, some in ways.items():
        if any(rest == frozenset(w for w in way if not _empty(w)) for way in some):
            return meant, game
    if game is not None and rest and any(rest <= frozenset().union(*some) and any(
            frozenset(w for w in way if not _empty(w)) <= rest for way in some)
            for some in [ways["зовут"]]):
        return "зовут", game
    return None, game


@lru_cache(maxsize=1024)
def _empty(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    r = DEFAULT_MORPHOLOGY.best(word)
    return r is not None and r.part_of_speech in {
        "preposition", "conjunction", "particle", "interjection"} and word != "не"


# --- the table -------------------------------------------------------------------------------

@dataclass
class _Table:
    name: str
    game: object
    state: Hashable
    me: int
    path: list = field(default_factory=list)
    last: tuple[Hashable, Thought] | None = None


class Tables:
    """Every table there is, and one mind for all of them."""

    def __init__(self) -> None:
        self._open: OrderedDict[Hashable, _Table] = OrderedDict()
        self._minds: dict[str, Mind] = {}
        self._one = Lock()  # one mind, one thought at a time

    def plays(self, who: Hashable) -> bool:
        return who in self._open

    def mind(self, name: str) -> Mind:
        if name not in self._minds:
            kind = KINDS[name]
            self._minds[name] = Mind.load(kind.learned, thoughts=kind.thoughts) if (
                kind.learned is not None and kind.learned.exists()) else Mind(kind.thoughts)
        return self._minds[name]

    def said(self, who: Hashable, line: str) -> str | None:
        """What is answered at the table; ``None`` where the line is not about a game."""
        with self._one:
            return self._said(who, line)

    def _said(self, who: Hashable, line: str) -> str | None:
        table, (meant, name) = self._open.get(who), heard(line)
        if meant == "умеет ли" and (name or "играть" in _words(line)):
            return f"Да, в {name}. Сыграем?" if name else f"В {_listed(KINDS)}."
        if meant == "зовут":
            if name is None:
                return f"Давай. Во что? Умею в {_listed(KINDS)}."
            return self._begin(who, name)
        if table is None:
            return None
        if meant == "хватит":
            del self._open[who]
            return "Хорошо, закончили."
        if meant == "доска":
            return self._shown(table)
        if meant == "почему":
            return self._because(table)
        if meant == "первым" and table.game.turn(table.state) != table.me and not table.path:
            table.me = 1 - table.me
            return self._go(who, table)
        return self._moved(who, table, line)

    def _begin(self, who: Hashable, name: str) -> str:
        game = KINDS[name].make()
        state = game.start()
        table = self._open[who] = _Table(name, game, state, 1 - game.turn(state))
        self._open.move_to_end(who)
        while len(self._open) > _MOST:
            self._open.popitem(last=False)
        return f"Давай. {KINDS[name].how} Ты первый.\n{self._shown(table)}"

    def _shown(self, table: _Table) -> str:
        return f"```\n{KINDS[table.name].show(table.game, table.state, table.me)}\n```"

    def _moved(self, who: Hashable, table: _Table, line: str) -> str | None:
        kind = KINDS[table.name]
        told = " ".join(re.findall(r"[a-h][1-8]|[qrbn](?![a-z])|\d+", line.casefold())) if (
            table.name == "шахматы") else " ".join(re.findall(r"\d+", line))
        words = [w for w in re.findall(r"[^\W\d_]+", line) if not re.fullmatch(
            "[a-h]|[qrbn]", w.casefold())]
        if not told or len(words) > 3:
            return None  # («А ты читал книгу?»: one may talk over a board)
        ways = {re.sub(r"\s", "", kind.goes(table.game, move)): move
                for move in table.game.moves(table.state)}
        move = ways.get(told.replace(" ", ""))
        if move is None:
            return f"Так нельзя. {kind.how}"
        table.path.append(table.state)
        table.state = table.game.after(table.state, move)
        return self._over(who, table) or self._go(who, table)

    def _go(self, who: Hashable, table: _Table) -> str:
        kind, mind = KINDS[table.name], self.mind(table.name)
        thought = mind.think(table.game, table.state)
        table.last = (table.state, thought)
        table.path.append(table.state)
        table.state = table.game.after(table.state, thought.move)
        said = f"Мой ход: {kind.goes(table.game, thought.move)}."
        if over := self._over(who, table):
            return f"{said} {over}"
        if thought.certain and thought.worth in {0.0, 1.0}:
            said += " Тут я уже выиграл." if thought.worth else " Похоже, проигрываю."
        return f"{said}\n{self._shown(table)}"

    def _over(self, who: Hashable, table: _Table) -> str | None:
        if (got := table.game.end(table.state)) is None:
            return None
        self.mind(table.name).remember(table.game, [*table.path, table.state], got)
        del self._open[who]
        mine = got[table.me]
        return ("Я выиграл." if mine == 1 else "Ты выиграл." if mine == 0 else "Ничья.") + (
            f"\n{self._shown(table)}")

    def _because(self, table: _Table) -> str | None:
        kind = KINDS[table.name]
        if table.last is None:
            return None
        state, thought = table.last
        if kind.called is None or not hasattr(table.game, "without"):
            return "Так по счёту выходит лучше всего." if not thought.certain or (
                thought.worth != 1) else "Так я точно выигрываю."
        return in_words(
            why(self.mind(table.name), table.game, state, thought, _ASKED_WHY),
            lambda place, mine: kind.called(table.game, state, place, mine),
            lambda move: kind.goes(table.game, move))


def _listed(names) -> str:
    *first, last = names
    return f"{', '.join(first)} и {last}"


__all__ = ["KINDS", "Tables", "heard", "lesson"]
