"""Word images (``DEBILGI_THOUGHT_IMAGE``, Я7): a word is met through the places it takes in
what people said; words with a like image, and what people said those are, tell what it may be,
and only as a guess. Nothing of it is written by hand."""

from collections import Counter

import pytest

from debilgi.language.semantic_graph import (
    image_guess,
    read_thoughts,
    thought_kinds,
    word_images,
)

WORLD = (
    "Петя пьёт сок утром.", "Оля наливает сок в кружку.", "Сок — это напиток.",
    "Ваня пьёт компот утром.", "Катя наливает компот в кружку.", "Компот — это напиток.",
    "Дима пьёт морс утром.", "Лена наливает морс в кружку.", "Морс — это напиток.",
    "Аня пьёт кефир утром.", "Таня наливает кефир в кружку.", "Кефир — это напиток.",
    "Миша пьёт чай утром.", "Ира наливает чай в кружку.", "Чай — это напиток.",
    "Петя ест яблоко на кухне.", "Оля моет яблоко под краном.", "Яблоко — это фрукт.",
    "Ваня ест грушу на кухне.", "Катя моет грушу под краном.", "Груша — это фрукт.",
    "Дима ест банан на кухне.", "Лена моет банан под краном.", "Банан — это фрукт.",
    "Петя любит сок.", "Оля любит яблоко.", "Ваня любит грушу.", "Катя любит морс.",
    # words nobody said what they are: they drink it, and they brew it
    "Аня пьёт какао утром.", "Таня заваривает какао в чайнике.",
    "Дима пьёт цикорий утром.", "Лена заваривает цикорий в чайнике.",
)


@pytest.fixture
def image_on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_IMAGE", "1")


def read_all(lines):
    return [t for line in lines for t in read_thoughts(line, perspective="other")]


def places_of(word, *lines):
    return word_images(read_all(lines)).get(word, Counter())


def world():
    thoughts = read_all(WORLD)
    return word_images(thoughts), thought_kinds(thoughts)


def test_what_people_said_a_thing_is_is_kept_apart_from_where_it_stands(image_on):
    images, kinds = world()
    assert kinds["сок"] == Counter({"напиток": 1})
    assert ("direct_object", "of", "пить") in images["сок"]
    assert not any("напиток" in place for place in images["сок"])
    assert "напиток" not in images


def test_a_word_is_guessed_from_words_that_stand_where_it_stands(image_on):
    images, kinds = world()
    guess = image_guess(places_of("квас", "Миша наливает квас в кружку."), images, kinds,
                        exclude={"квас"})
    assert guess is not None and guess.kind == "напиток"
    assert len(guess.words) >= 2


def test_a_word_only_ever_loved_is_like_nothing(image_on):
    images, kinds = world()
    assert image_guess(places_of("плед", "Миша любит плед."), images, kinds,
                       exclude={"плед"}) is None


def test_a_second_hop_goes_through_words_nobody_said_anything_of(image_on):
    images, kinds = world()
    places = places_of("отвар", "Миша заваривает отвар в чайнике.")
    guess = image_guess(places, images, kinds, exclude={"отвар"})
    assert guess is not None and guess.kind == "напиток"
    assert image_guess(places, images, kinds, exclude={"отвар"}, web=False) is None


def test_flag_off_no_guess(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_IMAGE", raising=False)
    images, kinds = world()
    assert image_guess(places_of("квас", "Миша наливает квас в кружку."), images, kinds,
                       exclude={"квас"}) is None
