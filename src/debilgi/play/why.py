"""«Why did you move so?», found out and not made up: what is on the board is taken away thing by
thing, and what the move does not outlive is its reason.

Nothing here knows a game. A mind of its own thinks about the position without the thing, so that
what was learned and counted about the real game is left as it was."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from debilgi.play.mind import Mind, Thought
from debilgi.play.rules import Rules

_LESS = 0.05    # by so little a move is no better than another
_MUCH = 0.1     # a lead no bigger than this hangs on nothing one could point at
_GLANCE = 150   # thoughts to see whether a thing may matter
_THOUGHTS = 1600  # and to be sure that it does


class Laid(Rules, Protocol):
    """A game with things that can be taken off the board."""

    def stands(self, state: Hashable) -> Mapping[Hashable, int]:
        """Whose thing stands at each place where one does."""

    def without(self, state: Hashable, place: Hashable) -> Hashable | None:
        """The same position with that thing gone, or None where the game can't be so."""


@dataclass(frozen=True, slots=True)
class Hangs:
    """A thing a move hangs on: how much of what made it better than the others goes with it."""

    place: Hashable
    mine: bool
    less: float
    instead: Hashable | None  # where it would go without it; None, and it was done to it


@dataclass(frozen=True, slots=True)
class Otherwise:
    """What would have come of the best of the moves that were worse."""

    move: Hashable
    reply: Hashable     # what the other would do then
    worth: float        # what would be left for the one who moved so
    sure: bool          # whether that is how it ends, and not how it looks


@dataclass(frozen=True, slots=True)
class Why:
    move: Hashable
    ends: float | None              # how it surely ends, when that is known
    only: bool                      # every other move surely loses
    hangs: tuple[Hangs, ...] = ()   # the strongest first; none, and it only seemed better
    worth: float = 0.0              # what the move was held to bring
    ahead: float = 0.0              # by how much more than the best of the worse ones
    otherwise: Otherwise | None = None


def worse_than(thought: Thought) -> tuple[Hashable, ...]:
    """The moves that are not as good as the one chosen."""
    return tuple(move for move, worth in thought.others if worth < thought.worth - _LESS)


def better_by(thought: Thought, move: Hashable, than: Iterable[Hashable]) -> float:
    """How much more a move is expected to bring than the best of those."""
    worths = dict(thought.others)
    return worths.get(move, 0.0) - max((worths[one] for one in than if one in worths), default=0.0)


def why(mind: Mind, game: Laid, state: Hashable, thought: Thought,
        thoughts: int = _THOUGHTS) -> Why:
    """What the move of ``thought`` hangs on."""
    def goes(other, place, whose, thoughts: int) -> Hangs | None:
        again = _apart(mind).think(game, other, thoughts)
        less = ahead - better_by(again, thought.move, than)
        # (another of those that were as good to begin with is no other way to go)
        return Hangs(place, whose == me, less, again.move if again.move in than else (
            thought.move)) if less > ahead / 2 else None

    me, found, than = game.turn(state), [], worse_than(thought)
    ends = thought.worth if thought.certain else None
    if not than:
        return Why(thought.move, ends, False)
    ahead = better_by(thought, thought.move, than)
    for place, whose in game.stands(state).items():
        if (other := game.without(state, place)) is None:
            continue
        if game.end(other) is not None:  # without it there is nothing left to choose
            found.append(Hangs(place, whose == me, ahead, thought.move))
            continue
        if thought.move not in game.moves(other):
            if whose != me:  # there is no such move without it: it was done to that very thing
                found.append(Hangs(place, False, 1.0, None))
            continue
        # what one throw of the dice shows may be the dice: it is looked at once more, and longer
        if goes(other, place, whose, _GLANCE) and (sure := goes(other, place, whose, thoughts)):
            found.append(sure)
    rest = [worth for move, worth in thought.others if move != thought.move]
    return Why(thought.move, ends, bool(rest) and max(rest) == 0 and thought.worth > 0,
               tuple(sorted(found, key=lambda one: -one.less)), thought.worth, ahead,
               _otherwise(mind, game, state, thought, than, thoughts))


def _otherwise(mind: Mind, game: Laid, state: Hashable, thought: Thought,
               than: Iterable[Hashable], thoughts: int) -> Otherwise | None:
    worths = dict(thought.others)
    move = max(than, key=lambda one: worths[one])
    after = game.after(state, move)
    if game.players != 2 or game.end(after) is not None:
        return None
    again = _apart(mind).think(game, after, thoughts)
    worth = 1 - again.worth
    return Otherwise(move, again.move, worth, bool(again.certain)) if worth < thought.worth - _LESS / 2 else None


def _apart(mind: Mind) -> Mind:
    """A mind that knows what this one learned to see, and keeps what it finds to itself."""
    apart = Mind(mind.thoughts, mind.dice.getrandbits(32))
    apart.at_once = False
    apart.reasons, apart.standings = dict(mind.reasons), mind.standings
    return apart


def in_words(told: Why, called: Callable[[Hashable, bool], str],
             goes: Callable[[Hashable], str]) -> str:
    """What was found out, for a person: ``called`` names a thing by its place and whose it is,
    ``goes`` a move."""
    if told.only:
        first = "Любой другой ход проигрывал. "
    elif told.ends == 1:
        first = "Так я точно выигрываю. "
    else:
        first = ""
    other = told.otherwise
    then = "" if other is None else (
        f" Если бы я пошёл {goes(other.move)}, ты ответил бы {goes(other.reply)}, и " + (
            "я бы проиграл." if other.sure and other.worth == 0 else
            f"мои шансы были бы {round(100 * other.worth)} из 100, а не "
            f"{round(100 * told.worth)}."))
    if not told.hangs or told.ends is None and told.ahead < _MUCH:
        return (first or "Ни одна вещь на доске сама этого не решила: по счёту так вышло "
                "немного лучше.") + (then if not first else "")
    top = told.hangs[0]
    if top.instead is None:
        return f"{first}Потому что там {called(top.place, top.mine)}."
    others = [h for h in told.hangs[1:3] if h.less > top.less / 2]
    said = f"{first}Из-за вот чего: {', '.join(called(h.place, h.mine) for h in (top, *others))}."
    return said + then
