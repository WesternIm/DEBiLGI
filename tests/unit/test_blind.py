"""Choosing at once with another: a mix hard to take advantage of, a feel for a game, habits."""

from __future__ import annotations

import random

from debilgi.games.pendulum import BOTTOM, CENTRE, PEAK, Pendulum, step, takes
from debilgi.play.blind import BlindMind, _by_feel
from debilgi.play.reads import Reads


class Grid:
    players = 2

    def __init__(self, *rows) -> None:
        self.rows = rows

    def start(self, dice):
        return "both"

    def choosers(self, state):
        return (0, 1) if state == "both" else ()

    def moves(self, state, who):
        return range(len(self.rows if who == 0 else self.rows[0]))

    def after(self, state, chosen, dice):
        return chosen[0], chosen[1]

    def end(self, state):
        if state == "both":
            return None
        got = self.rows[state[0]][state[1]]
        return got, 1 - got

    def seen(self, state, who):
        return state

    def guess(self, seen, dice):
        return seen


def table_bot(game, state, who, dice):
    if state.laid:
        return dice.randint(1, len(state.hands[who]) + 1) == 1
    return min(state.hands[who], key=lambda card: (
        (14 - card, abs(8 - card), card - 2)[state.phase] + dice.random() * 10))


def _by(feel):
    def choose(game, state, who, dice):
        ways = game.moves(state, who)
        return max(zip(feel.of(game.seen(state, who), ways), [dice.random() for _ in ways], ways,
                       strict=True))[2]
    return choose


def _match(game, me, other, games, dice, watch=None):
    got = 0.0
    for turn in range(games):
        seat, state = turn % 2, game.start(dice)
        while (end := game.end(state)) is None:
            chosen = {who: (me if who == seat else other)(game, state, who, dice)
                      for who in game.choosers(state)}
            if watch is not None and 1 - seat in chosen:
                watch(state, 1 - seat, chosen[1 - seat])
            state = game.after(state, chosen, dice)
        got += end[seat]
    return got / games


def test_who_takes_and_how_the_pendulum_goes() -> None:
    assert takes({0: 14, 1: 3}, PEAK) == (0, [])
    assert takes({0: 14, 1: 3}, BOTTOM) == (1, [])
    assert takes({0: 14, 1: 3, 2: 9}, CENTRE) == (2, [])
    assert takes({0: 4, 1: 6, 2: 5, 3: 5}, CENTRE) == (1, [2, 3])  # as near, the higher takes
    assert takes({0: 7, 1: 7}, PEAK) == (None, [0, 1])
    assert [step(PEAK, 3), step(CENTRE, 3), step(BOTTOM, 3)] == [CENTRE, BOTTOM, PEAK]
    assert step(PEAK, 2) == BOTTOM and step(PEAK, 2, 2) == PEAK


def test_a_game_keeps_its_cards_and_what_is_seen_holds_together() -> None:
    dice, met = random.Random(1), 0
    for players in (2, 3, 4):
        game = Pendulum(players)
        for _ in range(60):
            state = game.start(dice)
            while game.end(state) is None:
                for who in range(players):
                    seen = game.seen(state, who)
                    # what is guessed from what is seen looks the same to the one who guessed
                    assert game.seen(game.guess(seen, dice), who) == seen
                    met += any(state.unsure)
                    held = [*state.hands[who], *state.graves[who]]
                    assert len(held) == len(set(held))
                state = game.after(state, {who: dice.choice(game.moves(state, who))
                                           for who in game.choosers(state)}, dice)
            assert abs(sum(game.end(state)) - 1) < 1e-9
    assert met


def test_a_card_drawn_back_is_not_seen_by_the_others() -> None:
    game, dice, met = Pendulum(3), random.Random(2), 0
    for _ in range(200):
        state = game.start(dice)
        while game.end(state) is None:
            maybe = state.unsure[1]
            inside = [c for c in maybe if c in state.hands[1]]
            outside = [c for c in maybe if c in state.graves[1]]
            if not state.laid and inside and outside:
                met += 1
                def swapped(cards, one=inside[0], other=outside[0]):
                    turned = {one: other, other: one}
                    return tuple(sorted(turned.get(c, c) for c in cards))
                other = state._replace(
                    hands=(state.hands[0], swapped(state.hands[1]), state.hands[2]),
                    graves=(state.graves[0], swapped(state.graves[1]), state.graves[2]))
                assert other != state
                assert game.seen(state, 0) == game.seen(other, 0)
            state = game.after(state, {who: dice.choice(game.moves(state, who))
                                       for who in game.choosers(state)}, dice)
    assert met > 20


def test_its_mix_can_hardly_be_taken_advantage_of() -> None:
    for grid, worth in ((Grid((0.5, 0.25, 1.0), (0.75, 0.5, 0.25), (0.0, 0.75, 0.5)), 0.5),
                        (Grid((1.0, 0.0), (0.0, 0.5)), 1 / 3)):
        shares = [share for _, share in BlindMind(6000, seed=1).choose(grid, "both", 0).shares]
        least = min(sum(s * row[at] for s, row in zip(shares, grid.rows, strict=True))
                    for at in range(len(grid.rows[0])))
        assert worth - least < 0.06


def test_a_feel_comes_of_playing_with_itself_and_is_kept_by_game(tmp_path) -> None:
    game, dice, mind = Pendulum(2), random.Random(3), BlindMind(seed=3)
    mind.practise(game, 3000)
    anyhow = lambda game, state, who, dice: dice.choice(game.moves(state, who))  # noqa: E731
    assert _match(game, _by(mind.feel), anyhow, 300, dice) > 0.8
    feel = mind.feel
    mind.practise(Pendulum(3), 5)
    assert mind.feel is not feel and len(mind.feels) == 2
    mind.save(tmp_path / "feel.gz")
    kept = BlindMind.load(tmp_path / "feel.gz", seed=4)
    seen = game.seen(game.start(dice), 0)
    for name in mind.feels:
        assert kept.feels[name].told == mind.feels[name].told
    assert kept.choose(game, seen, 0, looks=20).move in range(2, 15)


def test_a_habit_is_read() -> None:
    game, dice, mind, reads = Pendulum(2), random.Random(5), BlindMind(seed=5), Reads()
    mind.practise(game, 3000)
    plain = _by(mind.feel)
    _match(game, plain, table_bot, 20, dice,
           watch=lambda state, who, way: mind.watch(game, state, who, way, reads))
    # the one thing it hangs its card on is found: where the pendulum is
    believed = reads.believed()
    assert max(believed, key=believed.get) == 1 and reads.trust() > 0.7
    state = game.start(dice)._replace(phase=PEAK)
    odds = reads.expects(game.seen(state, 1), state.hands[1])
    assert sum(odds[-4:]) > 2 * sum(odds[:4])
    # a mix is for one who may read it; this one is met with what is best
    seen, sure = game.seen(state, 0), 0
    for _ in range(20):
        shares = mind.choose(game, seen, 0, looks=20, reads={1: reads}).shares
        sure += max(share for _, share in shares) == 1
    assert sure > 12


def test_one_who_goes_anyhow_is_no_trouble() -> None:
    game, dice, mind, reads = Pendulum(2), random.Random(7), BlindMind(60, seed=7), Reads()
    mind.practise(game, 4000)
    anyhow = lambda game, state, who, dice: dice.choice(game.moves(state, who))  # noqa: E731
    _match(game, anyhow, anyhow, 20, dice,
           watch=lambda state, who, way: mind.watch(game, state, who, way, reads))

    def me(game, state, who, dice):
        return mind.choose(game, game.seen(state, who), who, reads={1 - who: reads}).move
    assert _match(game, me, anyhow, 12, dice) > 0.8


def test_one_who_chooses_as_it_would_is_not_taken_for_a_habit() -> None:
    game, dice, mind, reads = Pendulum(2), random.Random(6), BlindMind(seed=6), Reads()
    mind.practise(game, 3000)

    def alike(game, state, who, dice):
        ways = game.moves(state, who)
        return dice.choices(ways, _by_feel(mind.feel.of(game.seen(state, who), ways)))[0]

    _match(game, alike, alike, 20, dice,
           watch=lambda state, who, way: mind.watch(game, state, who, way, reads))
    assert reads.trust() < 0.2


def test_a_change_of_style_is_followed() -> None:
    reads = Reads()
    for way, times in (("a", 80), ("b", 50)):
        for _ in range(times):
            reads.watch("here", "ab", way, (0.5, 0.5))
        first, second = reads.expects("here", "ab")
        assert (first if way == "a" else second) > 0.75
    assert reads.trust() > 0.4


def test_a_game_that_goes_round_comes_to_an_answer() -> None:
    class Round:
        """Both push; only when both push the same way does it end, and it may go round for ever."""

        players = 2

        def start(self, dice):
            return 0

        def choosers(self, state):
            return (0, 1) if state != 3 else ()

        def moves(self, state, who):
            return (0, 1)

        def after(self, state, chosen, dice):
            return 3 if state == 2 and chosen[0] == chosen[1] == 1 else (state + chosen[0]) % 3

        def end(self, state):
            return (1.0, 0.0) if state == 3 else None

        def seen(self, state, who):
            return state

        def guess(self, seen, dice):
            return seen

    class Never(Round):
        def after(self, state, chosen, dice):
            return (state + 1) % 3

    for game in (Round(), Never()):
        mind = BlindMind(200, seed=1)
        mind.practise(game, 5)
        assert mind.choose(game, 0, 0).move in (0, 1)


def test_what_it_says_of_its_choice_adds_up() -> None:
    reads = Reads()
    for _ in range(200):
        reads.watch("both", range(2), 0, (0.5, 0.5))
    for seed in range(10):
        choice = BlindMind(20, seed).choose(Grid((0.5, 0.5), (0.5, 0.5)), "both", 0,
                                            reads={1: reads})
        assert abs(sum(share for _, share in choice.shares) - 1) < 1e-9
