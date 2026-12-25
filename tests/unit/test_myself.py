"""Which part of the mind has been right, and going by it no further than that."""

import random

from debilgi.games.boards import Rows
from debilgi.play.mind import Mind, named
from debilgi.play.myself import Myself, clearest


def test_it_relies_on_a_part_as_far_as_it_came_true():
    dice, me = random.Random(1), Myself()
    assert me.relies("glance", 0.3) == 0.0  # nothing is known of it yet
    for _ in range(600):
        me.saw("glance", 0.3, dice.random() < 0.95)
        me.saw("glance", 0.03, dice.random() < 0.6)
        me.saw("count", 0.3, dice.random() < 0.3)
    assert 0.88 < me.relies("glance", 0.3) < 0.97
    assert 0.45 < me.relies("glance", 0.03) < 0.65
    assert me.relies("count", 0.3) < 0.4
    again = Myself.of(me.told())
    assert again.relies("glance", 0.3) == me.relies("glance", 0.3)


def test_a_few_lucky_times_are_not_enough():
    me = Myself()
    for _ in range(3):
        me.saw("glance", 0.3, True)
    assert me.relies("glance", 0.3) < 0.8


def test_a_part_that_begins_to_fail_is_soon_relied_on_less():
    me = Myself()
    for _ in range(300):
        me.saw("glance", 0.3, True)
    before = me.relies("glance", 0.3)
    for _ in range(60):
        me.saw("glance", 0.3, False)
    assert me.relies("glance", 0.3) < before - 0.15


def test_what_is_clearest_is_told_with_how_clear_it_is():
    assert clearest({"a": 0.5, "b": 0.2, "c": 0.4}) == ("a", 0.5 - 0.4)
    assert clearest({"a": 0.5}) is None


def test_it_keeps_a_record_of_itself_while_it_plays_and_saves_it(tmp_path):
    game, mind = Rows(4, 4, 4), Mind(thoughts=400, seed=3)
    mind.think(game, game.start())
    record = mind.myself[named(game)].record
    assert any(part.startswith("after") for part, _ in record)
    mind.save(tmp_path / "mind.json.gz")
    kept = Mind.load(tmp_path / "mind.json.gz")
    assert kept.myself[named(game)].record == record


def test_where_its_first_counting_always_came_true_it_counts_no_further():
    game, mind = Rows(4, 4, 4), Mind(thoughts=400, seed=3)
    of_me = mind.myself[named(game)] = Myself()
    for shade in range(13):
        of_me.record["after 64", shade] = [200.0, 0.0]
    looks, look = [], mind._look
    mind._look = lambda *a: (looks.append(1), look(*a))
    mind.dice.random = lambda: 0.5  # no checking this time
    mind.think(game, game.start())
    assert len(looks) == 64
    mind.at_once = False
    looks.clear()
    mind.memory.clear()
    mind.think(game, game.start())
    assert len(looks) > 64


def test_a_way_seen_to_lose_is_never_what_it_holds_for_best():
    # the other wins next at the one free place of a row, whatever a hunch says of the others
    game, mind = Rows(3, 3, 3), Mind(thoughts=300, seed=5)
    mind.practise(game, 12)
    for seed in range(20):
        dice, state = random.Random(seed), game.start()
        while game.end(state) is None:
            assert mind.think(game, state).move in game.moves(state)
            state = game.after(state, dice.choice(game.moves(state)))
