"""Pendulum, the card game of the bot's owner, by its rules alone.

Everyone has a whole suit, 2 to ace. All lay a card at once and unseen; then, at once, each may
spend their one shift, and every shift moves the pendulum a step. At the peak the highest card
takes, at the centre the one nearest to the mean, at the bottom the lowest; equal cards burn first.
Who takes gets the cards that did not burn and, if some did, draws one of their own burnt ones back
unseen by the others. Jacks and up are two points, the rest one.
"""

from __future__ import annotations

import random
from typing import NamedTuple

PEAK, CENTRE, BOTTOM = 0, 1, 2


class Table(NamedTuple):
    phase: int
    hands: tuple[tuple[int, ...], ...]
    graves: tuple[tuple[int, ...], ...]
    # cards of each that the others cannot place: some of them are in the hand, the rest burnt
    unsure: tuple[tuple[int, ...], ...]
    points: tuple[int, ...]
    shifts: tuple[bool, ...]
    laid: tuple[int, ...]  # the cards on the table; empty while they are being chosen


class Sight(NamedTuple):
    who: int
    phase: int
    hand: tuple[int, ...]
    laid: int
    others: tuple[tuple, ...]  # of each: surely in the hand, unsure, how many of these in the hand
    points: tuple[int, ...]
    shifts: tuple[bool, ...]
    choosing: bool
    graves: tuple[tuple[int, ...], ...]


def worth(card: int) -> int:
    return 2 if card > 10 else 1


def step(phase: int, playing: int, steps: int = 1) -> int:
    for _ in range(steps):
        phase = (phase + 1) % 3
        if playing == 2 and phase == CENTRE:
            phase = BOTTOM
    return phase


def takes(laid: dict[int, int], phase: int) -> tuple[int | None, list[int]]:
    """Who takes, and whose cards burnt."""
    cards = list(laid.values())
    burnt = [who for who, card in laid.items() if cards.count(card) > 1]
    left = {who: card for who, card in laid.items() if who not in burnt}
    if not left:
        return None, burnt
    total, many = sum(left.values()), len(left)
    cost = {PEAK: lambda c: -c, CENTRE: lambda c: abs(c * many - total), BOTTOM: lambda c: c}[phase]
    return min(left, key=lambda who: (cost(left[who]), -left[who])), burnt


class Pendulum:
    def __init__(self, players: int = 2) -> None:
        self.players = players

    def start(self, dice: random.Random) -> Table:
        n = self.players
        nothing = ((),) * n
        return Table(dice.choice((PEAK, BOTTOM)) if n == 2 else dice.randrange(3),
                     (tuple(range(2, 15)),) * n, nothing, nothing, (0,) * n, (True,) * n, ())

    def choosers(self, state: Table):
        if state.laid:
            return [who for who, card in enumerate(state.laid) if card and state.shifts[who]]
        playing = [who for who, hand in enumerate(state.hands) if hand]
        return playing if len(playing) > 1 else []

    def moves(self, state: Table, who: int):
        return (False, True) if state.laid else state.hands[who]

    def after(self, state: Table, chosen, dice: random.Random) -> Table:
        if not state.laid:
            hands = tuple(tuple(c for c in hand if c != chosen.get(who))
                          for who, hand in enumerate(state.hands))
            state = state._replace(hands=hands, laid=tuple(
                chosen.get(who, 0) for who in range(self.players)))
            return state if self.choosers(state) else self._shown(state, (), dice)
        return self._shown(state, [who for who, shift in chosen.items() if shift], dice)

    def _shown(self, state: Table, shifted, dice: random.Random) -> Table:
        laid = {who: card for who, card in enumerate(state.laid) if card}
        phase = step(state.phase, len(laid), len(shifted))
        taker, burnt = takes(laid, phase)
        hands, graves = list(state.hands), list(state.graves)
        unsure, points = list(state.unsure), list(state.points)
        for who, card in laid.items():
            if card in unsure[who]:
                unsure[who] = tuple(c for c in unsure[who] if c != card)
            if who in burnt:
                graves[who] = (*graves[who], card)
        if taker is not None:
            points[taker] += sum(worth(c) for who, c in laid.items() if who not in burnt)
            if burnt and graves[taker]:
                back = dice.choice(graves[taker])
                if len(graves[taker]) > 1 or unsure[taker]:
                    unsure[taker] = tuple(sorted({*unsure[taker], *graves[taker]}))
                graves[taker] = tuple(c for c in graves[taker] if c != back)
                hands[taker] = tuple(sorted((*hands[taker], back)))
        left = sum(bool(hand) for hand in hands)
        if left == 1:
            last = next(who for who, hand in enumerate(hands) if hand)
            points[last] += sum(map(worth, hands[last]))
            hands[last] = ()
        return Table(step(phase, left), tuple(hands), tuple(graves), tuple(unsure), tuple(points),
                     tuple(s and who not in shifted for who, s in enumerate(state.shifts)), ())

    def end(self, state: Table):
        if state.laid or any(state.hands):
            return None
        best = max(state.points)
        share = 1 / state.points.count(best)
        return tuple(share if p == best else 0.0 for p in state.points)

    def seen(self, state: Table, who: int) -> Sight:
        others = []
        for at, hand in enumerate(state.hands):
            if at == who:
                others.append(())
                continue
            # a card on the table is still in the hand as far as the others know
            held = tuple(sorted((*hand, state.laid[at]))) if state.laid and state.laid[at] else hand
            sure = tuple(c for c in held if c not in state.unsure[at])
            others.append((sure, state.unsure[at], len(held) - len(sure)))
        return Sight(who, state.phase, state.hands[who], state.laid[who] if state.laid else 0,
                     tuple(others), state.points, state.shifts, not state.laid, tuple(
                         g if at == who else tuple(c for c in g if c not in state.unsure[at])
                         for at, g in enumerate(state.graves)))

    def guess(self, seen: Sight, dice: random.Random) -> Table:
        hands, graves, laid = [], [], []
        unsure = []
        for at, other in enumerate(seen.others):
            if at == seen.who:
                hands.append(seen.hand)
                graves.append(seen.graves[at])
                laid.append(seen.laid)
                unsure.append(())
                continue
            sure, maybe, many = other
            held = set(dice.sample(maybe, many)) if many else set()
            hand = tuple(sorted((*sure, *held)))
            graves.append((*seen.graves[at], *(c for c in maybe if c not in held)))
            card = dice.choice(hand) if not seen.choosing and hand else 0
            hands.append(tuple(c for c in hand if c != card))
            laid.append(card)
            unsure.append(maybe)
        return Table(seen.phase, tuple(hands), tuple(graves), tuple(unsure), seen.points,
                     seen.shifts, () if seen.choosing else tuple(laid))
