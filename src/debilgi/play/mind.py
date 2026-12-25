"""A mind for games it is told only the rules of.

It thinks as one does over a board: «I go here, then they go there». Three things are given and are
the same for any game: to look at what comes of a move, to play on from there at random and see
how it ends, and to remember how things ended. What a line, a fork or a good corner is, nobody
tells it; what is good is what ends well.

* Where the game may go is a tree. The branch looked at next is one that has ended well for whoever
  moves there, or one hardly looked at yet (UCT, Kocsis and Szepesvari 2006).
* A position whose end is certain is known and not guessed (Winands and others 2008): a move that
  wins at once is worth all, and a position is lost only when every move there is.
* What a position was worth is kept from game to game, so a position met before is no riddle. It is
  kept by the rules it was met under: the same board may be won by one game and lost by another.
* A way that comes back to where it has been has brought nobody anything so far, and one played on
  for too long neither. That is said of the way and not of the position, so it is counted as an even
  end and never as a certain one.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import random
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path

from debilgi.play.myself import Myself, clearest
from debilgi.play.reasons import Board, Reasons, decided
from debilgi.play.rules import Rules
from debilgi.play.standing import Standing, Things

THOUGHTS = 20000    # how many times at most the game is played on in the head for one move
_PAUSE = 500        # after so many it is asked whether more thinking could change the choice
_CLEARLY = 4.0      # one move is clearly better when it is by so many errors of the count
_LESS = 0.3         # and how much where a look is worth more than a game at random
_FORCED = 0.5       # how much a way draws that leaves the other but one answer
_MUCH = 0.03        # a move that betters how one stands by more than this leaves things in the air
_IN_THE_AIR = 6     # so many such moves at most are followed
_CAREFUL = 3        # how many times it thinks over what it learned while it plays with care
_BEST = 0.5         # how much what comes if both go their best weighs beside what came on the whole
_CURIOUS = 1.0      # how much a branch hardly looked at draws
_GLANCE = 3.0       # how a way looks at a glance is worth so many looks
_KNOWS = 300        # a hunch put right less often than that is not gone by yet
_LONG = 400         # a game played on at random for so many moves is left as nobody's
_TRUST = 500.0      # what is remembered of a position weighs no more than so many new looks
_AGAIN = 5          # a game that was played is thought over with so many times the thoughts
_UNSURE = 1         # back to where so many positions before stayed open
_RELY = 0.85        # a glance that comes true so often is gone by with no counting
_CHECKS = 0.05      # how often it is counted out all the same
_FIRST = 16         # after so many looks, and twice and four times, it asks itself if that will do
_AS_GOOD = 0.02     # a move that brings no less than the best one by more than this was right
_KEPT = 3           # how what is kept is written down


def named(game: Rules) -> str:
    """The rules a game is played by, told from others: what it is and all that it is set to.
    Where it begins (``opens``) is no rule: what was learned holds wherever it began."""
    kind = type(game)
    told = {name: value for one in reversed(kind.__mro__) for name, value in vars(one).items()
            if not name.startswith("__") and not callable(value)
            and not isinstance(value, (property, classmethod, staticmethod))}
    told.update(getattr(game, "__dict__", {}))
    told.pop("opens", None)
    return f"{kind.__module__}.{kind.__qualname__} {sorted(told.items(), key=itemgetter(0))!r}"


@dataclass(slots=True)
class _Place:
    """A position in the tree: what was seen past it, for each player."""

    turn: int
    ways: list[Hashable]
    seen: float = 0.0
    got: list[float] = field(default_factory=list)
    after: dict[Hashable, Hashable] = field(default_factory=dict)
    certain: tuple[float, ...] | None = None
    stands: float | None = None   # how the first player stands there if both go their best from it
    parts: dict[Hashable, list] = field(default_factory=dict)    # what of reasons each way touches
    hunch: dict[Hashable, float] = field(default_factory=dict)   # how each way looks at a glance


@dataclass(frozen=True, slots=True)
class Thought:
    """The move chosen, what it is expected to bring, and whether that is certain."""

    move: Hashable
    worth: float
    certain: bool
    others: tuple[tuple[Hashable, float], ...] = ()
    at_once: bool = False  # gone by a glance; ``worth`` is then how far that may be relied on


class Mind:
    at_once = True  # goes by a glance where its glances have come true
    forks = True  # looks for two places to win at next, with one answer to them

    def __init__(self, thoughts: int = THOUGHTS, seed: int | None = None) -> None:
        self.thoughts = thoughts
        self.dice = random.Random(seed)
        self._name = ""  # the rules of the game that is thought about
        # by the rules of a game, why moves win or lose in it
        self.reasons: dict[str, Reasons] = {}
        self._why: Reasons | None = None
        # by the rules of a game, how well one stands in it, seen by what is on the board
        self.standings: dict[str, Standing] = {}
        self._stands: Standing | None = None
        # by the rules of a game, a position (as text) -> how often it was met and what each player
        # got from there
        self.memory: dict[str, dict[str, list[float]]] = {}
        # the same, a position -> how it surely ends, once that was seen to the end
        self.sure: dict[str, dict[str, tuple[float, ...]]] = {}
        # by the rules of a game, how often each part of the mind was right in it
        self.myself: dict[str, Myself] = {}

    # thinking

    def think(self, game: Rules, state: Hashable, thoughts: int | None = None) -> Thought:
        tree: dict[Hashable, _Place] = {}
        self._name = named(game)
        self._why = self._reasons_of(game)
        stands = self.standings.get(self._name)
        self._stands = stands if stands is not None and stands.adds else None
        root = self._place(game, state, tree)
        if not root.ways:
            raise ValueError("the game has ended")
        root.certain = None  # how it ends may be known, and the move to it is still to be found
        of_me = self.myself.setdefault(self._name, Myself())
        # what it held for best at a glance and after some counting, and how clearly
        held: dict[str, tuple[Hashable, float]] = {}
        goes_on = not self.at_once or self.dice.random() < _CHECKS
        if (glance := clearest({
                way: root.hunch[way] for way in root.ways if way in root.hunch})) is not None:
            held["glance"] = glance
            if not goes_on and (relied := of_me.relies("glance", glance[1])) >= _RELY:
                return Thought(glance[0], relied, False, tuple(root.hunch.items()), True)
        most = enough = thoughts or self.thoughts
        for count in range(most):
            if root.certain is not None or (
                    count and not count % _PAUSE and self._clear(tree, root, most - count)):
                break
            if count >= _FIRST and not count & (count - 1) and (now := clearest({
                    way: tree[root.after[way]].seen for way in root.ways
                    if way in root.after})) is not None:
                held[f"after {count}"] = now = (now[0], now[1] / count)
                if not goes_on and of_me.relies(f"after {count}", now[1]) >= _RELY:
                    held.clear()
                    break
            self._look(game, state, tree)
        if self._why is not None:
            self._put_right(tree)
        for at in {state, *root.after.values()}:
            if tree[at].ways:
                self._keep(self._name, repr(at), tree[at])
        me, even = root.turn, 1 / game.players
        there = {move: tree[root.after[move]] for move in root.after}
        looked = {move: there[move].seen if move in there else 0.0 for move in root.ways}
        sure = {move: move in there and there[move].certain is not None for move in root.ways}
        worths = {move: self._worth_of(there[move], me) if looked[move] or sure[move] else even
                  for move in root.ways}
        open_ = [m for m in root.ways if not sure[m]]
        # of moves whose end is not certain, the one looked at most is the one that kept ending
        # well: one seen once and won by luck is no better for it. With no time to look at them all,
        # one not looked at may be anything
        if all(looked[m] for m in open_):
            most = max((looked[m] for m in open_), default=0.0)
            open_ = [m for m in open_ if looked[m] == most]
        best = max((worths[m] for m in open_), default=-1.0)
        choice = [m for m in open_ if worths[m] == best]
        # what is certain is better than that when it brings no less, and a certain loss never is
        top = max((worths[m] for m in root.ways if sure[m]), default=-1.0)
        if not choice or top >= best and top > 0:
            choice = [m for m in root.ways if sure[m] and worths[m] == top]
        move = self.dice.choice(choice)
        if enough >= _KNOWS:  # what was counted out says what it was right to hold for best
            for part, (one, clearly) in held.items():
                of_me.saw(part, clearly, bool(looked[one] or sure[one]) and (
                    worths[one] >= worths[move] - _AS_GOOD))
        return Thought(move, worths[move], sure[move], tuple(worths.items()))

    def _put_right(self, tree) -> None:
        """What was counted out sets right how it looked at a glance."""
        for place in tree.values():
            if place.seen < 40 or not place.parts:
                continue
            me = place.turn
            worth = {way: self._worth_of(tree[place.after[way]], me) for way in place.ways
                     if way in place.after and (tree[place.after[way]].seen >= 5
                                                or tree[place.after[way]].certain)}
            if len(worth) > 1:
                usual = sum(worth.values()) / len(worth)
                for way, one in worth.items():
                    self._why.hunch.learn(place.parts[way], one - usual)

    @staticmethod
    def _clear(tree, root: _Place, left: int) -> bool:
        """Whether the choice is made: an easy move takes a moment, a hard one all the time."""
        looks = sorted(((tree[at].seen, tree[at].got[root.turn] / tree[at].seen)
                        for at in root.after.values() if tree[at].seen), reverse=True)
        if len(looks) < 2:
            return len(root.ways) == 1
        (first, worth), (second, _) = looks[:2]
        return first - second > left or all(
            worth - other > _CLEARLY * math.sqrt(0.25 / first + 0.25 / seen)
            for seen, other in looks[1:])

    def _place(self, game: Rules, state: Hashable, tree) -> _Place:
        place = tree.get(state)
        if place is None:
            ended = game.end(state)
            ways = [] if ended is not None else list(game.moves(state))
            place = _Place(game.turn(state), ways, got=[0.0] * game.players, certain=ended)
            name, at = self._name, repr(state)
            known = self.memory.get(name, {}).get(at) if ended is None else None
            if ended is None and (sure := self.sure.get(name, {}).get(at)) is not None:
                place.certain = sure
            elif known:
                share = min(1.0, _TRUST / known[0])
                place.seen, place.got = known[0] * share, [g * share for g in known[1:]]
            tree[state] = place
            if place.certain is None and self._why is not None:
                self._see(game, state, place, tree)
            if place.certain is None and self._stands is not None:
                place.hunch = self._glances(game, state, place)
        return place

    def _glances(self, game: Things, state: Hashable, place: _Place) -> dict[Hashable, float]:
        """By how much each way would better how one stands."""
        stands, back = self._stands, place.turn == 1
        now = stands.of(game, state)
        out = {}
        for move in place.ways:
            then = stands.of(game, game.after(state, move))
            out[move] = now - then if back else then - now
        return out

    def _weighed(self, game: Things, state: Hashable, place: _Place) -> tuple[float, float]:
        """How one stands once what is in the air has come down: each in turn does what betters
        their standing most, for as long as it does by much, and whoever would be worse off for it
        stops there."""
        stands, line, hunch = self._stands, [], place.hunch
        for _ in range(_IN_THE_AIR):
            line.append((game.turn(state), stands.of(game, state)))
            move = max(hunch, key=hunch.get) if hunch else None
            if move is None or hunch[move] < _MUCH:
                break
            state = game.after(state, move)
            if (end := game.end(state)) is not None:
                line.append((game.turn(state), end[0]))
                break
            hunch = self._glances(game, state, _Place(game.turn(state), game.moves(state)))
        worth = line[-1][1]
        for turn, look in reversed(line[:-1]):
            worth = min(look, worth) if turn else max(look, worth)
        return worth, 1 - worth

    def _see(self, game: Board, state: Hashable, place: _Place, tree) -> None:
        """What is seen at a glance: a move that wins at once, and what must not be left to the
        other. The reasons only say where to look; what is seen is made sure of by the rules."""
        why, me, places = self._why, place.turn, game.places(state)
        seen = {move: why.about(places, game.lands(state, move), me) for move in place.ways}
        for move, (wins, *_) in seen.items():
            if wins:
                then = game.after(state, move)
                end = game.end(then)
                if end is not None and end[me] >= 1:
                    place.after[move] = then
                    self._place(game, then, tree)
                    place.certain = end
                    return
        for move, (*_, next_) in seen.items() if self.forks else ():
            # two places to win at next, and one answer to them: no reason of its own, it is made
            # of those there are. Here too the rules say whether it is so
            if len(next_) > 1 and decided(game, state, move, 2):
                then = place.after[move] = game.after(state, move)
                won = tuple(float(player == me) for player in range(game.players))
                self._place(game, then, tree).certain = place.certain = won
                return
        near = [move for move, one in seen.items() if one[1]]
        place.parts = {move: one[3] for move, one in seen.items()}
        if why.hunch.wrong[0] > _KNOWS:
            place.hunch = {move: why.hunch.of(one[3]) for move, one in seen.items()}
        lost, kept = None, []
        for move in place.ways:
            end = self._leaves(game, state, move, near, me) if near else None
            if end is None and seen[move][2]:
                end = game.end(game.after(state, move))
                end = end if end is not None and end[me] <= 0 else None
            if end is None:
                kept.append(move)
            else:
                lost = end
        if kept:
            place.ways = kept
        elif lost is not None:
            place.certain = lost

    @staticmethod
    def _leaves(game: Rules, state: Hashable, move: Hashable, near, me: int):
        """How it ends if after this move the other goes where they were seen to win, if so."""
        then = game.after(state, move)
        if game.end(then) is not None or game.turn(then) == me:
            return None
        ways = game.moves(then)
        for reply in near:
            if reply in ways and (end := game.end(game.after(then, reply))) and end[me] <= 0:
                return end
        return None

    def _look(self, game: Rules, state: Hashable, tree) -> None:
        """Once down the tree, on to an end, and what came of it back up."""
        path, place, been, got = [state], tree[state], {state}, None
        while place.certain is None:
            new = [m for m in place.ways if m not in place.after]
            if place.hunch:
                move = self._draws(tree, place)
            else:
                move = self.dice.choice(new) if new else self._draws(tree, place)
            if move not in place.after:
                place.after[move] = game.after(state, move)
            state = place.after[move]
            if state in been:
                got = (1 / game.players,) * game.players
                break
            been.add(state)
            path.append(state)
            fresh = state not in tree
            place = self._place(game, state, tree)
            if fresh:
                break
        if got is None:
            got = place.certain or (self._played_on(game, state) if self._stands is None
                                    else self._weighed(game, state, place))
            if self._stands is not None:
                place.stands = got[0]
        for at in reversed(path):
            place = tree[at]
            place.seen += 1
            for player, share in enumerate(got):
                place.got[player] += share
            if place.certain is None:
                self._settle(tree, place)
                if self._stands is not None and place.after:
                    known = [one.certain[0] if one.certain else one.stands
                             for at in place.after.values() if (one := tree.get(at)) is not None]
                    known = [one for one in known if one is not None]
                    if known:
                        place.stands = min(known) if place.turn else max(known)

    def _draws(self, tree, place: _Place) -> Hashable:
        me, spread = place.turn, math.log(place.seen + 1)
        curious = _CURIOUS if self._stands is None else _LESS
        best, move = -1.0, None
        usual = place.got[me] / place.seen if place.hunch and place.seen else 0.5
        for way in place.ways:
            if place.hunch:
                looks = usual + place.hunch[way]
                if way not in place.after:
                    pull = looks + curious * math.sqrt(spread / _GLANCE)
                    if pull > best:
                        best, move = pull, way
                    continue
            there = tree[place.after[way]]
            if there.certain is not None:
                if there.certain[me] <= 0 and move is not None:
                    continue  # nothing more to learn of a lost way
                pull = there.certain[me]
            else:
                got, seen = there.got[me], there.seen
                if place.hunch:
                    got, seen = got + _GLANCE * looks, seen + _GLANCE
                worth = got / seen
                if there.stands is not None:
                    worth += _BEST * ((1 - there.stands if me else there.stands) - worth)
                pull = worth + curious * math.sqrt(spread / seen)
                if self._stands is not None:
                    # where the other has few answers all of them are soon looked through
                    pull += _FORCED / (len(there.ways) * math.sqrt(there.seen))
            if pull > best:
                best, move = pull, way
        return move

    def _settle(self, tree, place: _Place) -> None:
        """A position is certain when a move there wins all, or when every move is certain."""
        me, ends = place.turn, []
        for way in place.ways:
            there = tree.get(place.after[way]) if way in place.after else None
            end = there.certain if there is not None else None
            if end is not None and end[me] >= 1:
                place.certain = end
                return
            ends.append(end)
        if all(end is not None for end in ends):
            place.certain = max(ends, key=lambda end: end[me])

    def _played_on(self, game: Rules, state: Hashable) -> tuple[float, ...]:
        for _ in range(_LONG):
            if (got := game.end(state)) is not None:
                return got
            state = game.after(state, self.dice.choice(game.moves(state)))
        return game.end(state) or (1 / game.players,) * game.players

    # reasons

    def _reasons_of(self, game: Rules) -> Reasons | None:
        """Why moves win in this game. A new one is met with what was understood in others."""
        if not hasattr(game, "places"):
            return None
        name = named(game)
        if name not in self.reasons:
            why = self.reasons[name] = Reasons(self.dice.random())
            why.borrow(one for at, one in self.reasons.items() if at != name)
        return self.reasons[name]

    def reflect(self, game: Rules, states: Sequence[Hashable]) -> None:
        """Go over a game that was played: see why it was decided, and from its end back where it
        could still have gone otherwise. Near the end that is soon known for certain, and what is
        certain there makes the position before it easier, so with every game more is known; what
        both sides only took for good, however often, is not learned for true that way."""
        why = self._reasons_of(game)
        if why is not None:
            why.learn(game, states)
        sure, open_ = self.sure.setdefault(named(game), {}), 0
        for state in reversed(states[:-1]):
            if repr(state) in sure:
                continue
            self.think(game, state, _AGAIN * self.thoughts)
            open_ += repr(state) not in sure
            if open_ > _UNSURE:
                break

    def feel_out(self, game: Things, times: int, with_care: int | None = None) -> None:
        """Play with itself quickly, to learn how well one stands by what is on the board. The
        first games are played anyhow, and the others with care for the answer, by what was learned
        from all before: only between players who take what is left to be taken is it seen what a
        thing is worth."""
        stands = self.standings.setdefault(named(game), Standing(self.dice.random()))
        if not stands.adds:
            stands.practise(game, times)
        careful = times * 3 // 10 if with_care is None else with_care
        for part in range(_CAREFUL):
            stands.practise(game, (careful + part) // _CAREFUL, care=True)

    def practise(self, game: Rules, times: int, thoughts: int = 300) -> None:
        """Play with itself and think over what happened."""
        for _ in range(times):
            states = [game.start()]
            while (got := game.end(states[-1])) is None:
                move = self.think(game, states[-1], thoughts).move
                states.append(game.after(states[-1], move))
            self.remember(game, states, got)

    @staticmethod
    def _worth_of(there: _Place, me: int) -> float:
        return there.certain[me] if there.certain is not None else there.got[me] / there.seen

    # remembering

    def _keep(self, name: str, at: str, place: _Place) -> None:
        """What was thought through once is not thought through again: how it surely ends, or all
        that was seen past it."""
        memory = self.memory.setdefault(name, {})
        if place.certain is not None:
            self.sure.setdefault(name, {})[at] = place.certain
            memory.pop(at, None)
        elif place.seen > memory.get(at, (0.0,))[0]:
            memory[at] = [place.seen, *place.got]

    def remember(self, game: Rules, states: list[Hashable], got: tuple[float, ...]) -> None:
        """A game that was played, position by position, and how it ended."""
        self.reflect(game, states)
        sure = self.sure.get(named(game), {})
        memory = self.memory.setdefault(named(game), {})
        for state in states:
            if repr(state) in sure:
                continue
            known = memory.setdefault(repr(state), [0.0] * (len(got) + 1))
            known[0] += 1
            for player, share in enumerate(got):
                known[player + 1] += share

    def save(self, path: Path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump({"version": _KEPT, "myself": {
                name: one.told() for name, one in self.myself.items()},
                       "memory": self.memory, "sure": self.sure,
                       "reasons": {name: why.told() for name, why in self.reasons.items()},
                       "standings": {name: [[repr(what), adds] for what, adds in one.adds.items()]
                                     for name, one in self.standings.items()}}, file,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path: Path, **settings) -> Mind:
        mind = cls(**settings)
        with gzip.open(path, "rt", encoding="utf-8") as file:
            kept = json.load(file)
        if kept.get("version") != _KEPT:
            return mind  # kept before it was told under which rules, so not to be relied on
        mind.memory = kept["memory"]
        mind.myself = {name: Myself.of(one) for name, one in kept.get("myself", {}).items()}
        mind.sure = {name: {at: tuple(end) for at, end in ends.items()}
                     for name, ends in kept["sure"].items()}
        for name, adds in kept.get("standings", {}).items():
            mind.standings[name] = one = Standing()
            one.adds = {ast.literal_eval(what): value for what, value in adds}
        mind.reasons = {name: Reasons.of(told) for name, told in kept["reasons"].items()}
        return mind
