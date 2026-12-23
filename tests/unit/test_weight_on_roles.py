"""The weight of a word lands through roles, the same in every language the web was taught."""

import importlib.util
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from debilgi.cognition.word_weight import WordWeights
from debilgi.language.marks import telling_in_russian

_OFFLINE = Path(__file__).parents[2] / "scripts" / "offline"
_WEIGHTS = WordWeights({"тупой": -0.9, "добрый": 1.0, "злой": -0.9, "красивый": 0.9}, {}, 1, "test")


@pytest.fixture(scope="module")
def bench():
    kept = dict(os.environ)
    for name in ("marks_bench", "web_bench", "weight_bench"):
        spec = importlib.util.spec_from_file_location(name, _OFFLINE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    yield module
    for name in set(os.environ) - set(kept):
        del os.environ[name]


@pytest.fixture(scope="module")
def taught(bench):
    return bench.taught(bench.signs_of(_WEIGHTS))


@pytest.fixture
def web(taught):
    return deepcopy(taught)


def _lands(web, line, language):
    return [(1 if one.sign > 0 else -1, one.on) for one in web.landings(line, language)]


def test_a_russian_line_that_says_what_someone_is():
    assert telling_in_russian("Ты тупой человек").words == (
        ("ты", "who"), ("тупой", "kind"), ("человек", "doing"))
    assert telling_in_russian("Этот нож тупой").state
    assert not telling_in_russian("Петя живёт в Омске").state


@pytest.mark.parametrize("language, line", [
    ("ru", "Ты тупой"), ("kk", "Сен ақымақсың"), ("en", "You are stupid"), ("tr", "Sen aptalsın")])
def test_a_bad_word_said_to_you_lands_on_you_in_any_language(web, language, line):
    assert _lands(web, line, language) == [(-1, "addressee")]


def test_a_bad_thing_hurts_no_one(web):
    assert _lands(web, "Кітап жаман", "kk") == [(-1, "thing")]
    assert _lands(web, "Тупой нож лежит на столе", "ru") == [(-1, "thing")]


def test_not_turns_it_round(web):
    assert _lands(web, "Сен ақымақ емессің", "kk") == [(1, "addressee")]
    assert _lands(web, "You are not stupid", "en") == [(1, "addressee")]


def test_it_lands_on_the_one_it_is_said_of(web):
    landing, = web.landings("Марат ақымақ", "kk")
    assert landing.on == "person"
    assert landing.whom == web.node("kk", "марат")


def test_the_weight_stays_when_the_russian_words_are_gone(web):
    web.forget_language("ru")
    assert _lands(web, "Сен ақымақсың", "kk") == [(-1, "addressee")]


@pytest.mark.parametrize("language, least", [("ru", 11), ("kk", 11), ("en", 8), ("tr", 10)])
def test_twelve_lines_in_each_language(bench, web, language, least):
    right, _, other = bench.check(web, language, "fresh")
    assert right >= least
    assert len(other) <= 2
