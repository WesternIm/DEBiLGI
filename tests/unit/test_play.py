"""The bot follows things it was told nothing about, and learns by its own tries."""

import ast
import random
from pathlib import Path

import pytest

import debilgi.play
from debilgi.games.follow import Round
from debilgi.play.player import Player
from debilgi.play.sight import Seen, Sight

STEPS = (dict(swaps=1, cups=2, pace=30), dict(pace=20), dict(pace=14), dict(pace=10),
         dict(path="line"))


def _play(player, seed, dice=None, **rules):
    game = Round(seed=seed, **rules)
    player.begin()
    for frame in game.show():
        player.watch(frame)
    choice = player.choose(dice)
    plus, opened = game.answer(choice.x, choice.y)
    return plus, choice, player.learn(plus, opened)


def _school(seed=1, count=50, **rules):
    player, dice = Player(), random.Random(seed)
    for i in range(count):
        _play(player, seed * 100_000 + i, dice, **STEPS[i * len(STEPS) // count], **rules)
    return player


def _score(player, count=20, **rules):
    player.learning = False
    return sum(_play(player, 7_000_000 + i, **rules)[0] for i in range(count)) / count


@pytest.fixture(scope="module")
def skill(tmp_path_factory):
    path = tmp_path_factory.mktemp("play") / "skill.json"
    _school().save(path)
    return path


def test_the_mind_knows_no_game():
    for file in Path(debilgi.play.__file__).parent.glob("*.py"):
        tree = ast.parse(file.read_text())
        names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not [n for n in names if n.startswith("debilgi.") and "play" not in n], file


@pytest.mark.parametrize(("kind", "deed"), [
    ("cups", "hidden:beside"),  # the ball rides under its cup
    ("pit", "hidden:there"),  # it stays, and only the cups go round
    ("blink", "odd"),  # nothing is hidden, one of many alike blinked
])
def test_the_same_mind_learns_each_game_from_plus_and_minus(kind, deed):
    player = _school(kind=kind)
    player.learning = False
    rounds = [_play(player, 7_000_000 + i, kind=kind) for i in range(20)]
    assert sum(r[0] for r in rounds) >= 19
    assert {r[1].deed for r in rounds} == {deed}


@pytest.mark.parametrize("rules", [
    dict(swaps=0), dict(cups=5, swaps=8, pace=8), dict(cups=7, swaps=8),
    dict(cups=4, path="ring"), dict(window=(1920, 700), pace=9), dict(rehide=True),
])
def test_what_was_learned_on_three_cups_holds_elsewhere(skill, rules):
    assert _score(Player.load(skill), **rules) >= 0.95


def test_passing_right_through_each_other_needs_foresight(skill):
    rules = dict(pace=8, swaps=8, path="line")
    seeing = _score(Player.load(skill), 30, **rules)
    blind = Player.load(skill)
    blind.motion.foresight = False
    assert seeing >= 0.9
    assert _score(blind, 30, **rules) <= seeing - 0.25


def test_a_ball_taken_away_is_told_from_one_lost_track_of(skill):
    player = Player.load(skill)
    first = _play(player, 1, stolen=True)
    assert first[2].kind == "gone"
    assert first[2].bits > 3
    kinds = [_play(player, 100 + i, stolen=bool(i % 3 == 0))[2].kind for i in range(1, 16)]
    assert kinds == ["gone" if i % 3 == 0 else "right" for i in range(1, 16)]
    # a cheat is no reason to forget how to follow, but it is one to be less sure
    assert _play(player, 500)[1].sure < _play(Player.load(skill), 500)[1].sure
    assert _score(player) >= 0.95


def test_when_the_rules_turn_round_it_learns_them_anew(skill):
    player, dice = Player.load(skill), random.Random(3)
    outcomes = [_play(player, 900 + i, dice, kind="pit")[0] for i in range(40)]
    assert sum(outcomes[:3]) < 3
    assert sum(outcomes[-15:]) >= 14


def test_what_cannot_be_followed_is_told_as_doubt(skill):
    player = Player.load(skill)
    player.learning = False
    shuffled = [_play(player, 40 + i, cloth=True)[1].follow for i in range(15)]
    plain = [_play(player, 40 + i)[1].follow for i in range(15)]
    assert sum(shuffled) / 15 < 0.8 < 0.95 < sum(plain) / 15


def test_two_alike_that_meet_and_part_are_kept_as_two_readings():
    sight = Sight()
    for step in range(9):  # they come together, are one for a while, and come apart
        x = 0.3 + 0.025 * step
        sight.watch((Seen(x, 0.5, (0.5,)), Seen(1 - x, 0.5, (0.5,))))
    sight.watch((Seen(0.5, 0.5, (0.5,)),))
    sight.watch((Seen(0.45, 0.5, (0.5,)), Seen(0.55, 0.5, (0.5,))))
    assert sum(share for share, _ in sight.weighed()) == pytest.approx(1)
    assert all(len(story.things) >= 2 for _, story in sight.weighed())


def test_the_skill_is_kept_between_lives(skill, tmp_path):
    player = Player.load(skill)
    player.save(tmp_path / "again.json")
    assert (tmp_path / "again.json").read_text() == skill.read_text()
    a, b = _play(player, 77), _play(Player.load(skill), 77)
    assert a[:2] == b[:2]
