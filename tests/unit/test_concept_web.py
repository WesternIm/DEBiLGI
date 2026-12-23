"""One web for all languages: what was told in one answers a question put in another."""

import importlib.util
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from debilgi.language.concept_web import ConceptWeb, Sounds

_OFFLINE = Path(__file__).parents[2] / "scripts" / "offline"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _OFFLINE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    kept = dict(os.environ)
    _load("marks_bench")
    module = _load("web_bench")
    yield module
    for name in set(os.environ) - set(kept):
        del os.environ[name]


@pytest.fixture(scope="module")
def taught(bench):
    return bench.taught()


@pytest.fixture
def web(taught):
    return deepcopy(taught)


def _ask(web, line, language):
    answer = web.ask(line, language)
    return answer and web.say(answer, language)


def test_words_of_four_languages_are_names_of_one_node(web):
    node = web.node("ru", "кошка")
    assert {language: web.word(node, language) for language in ("kk", "en", "tr")} == {
        "kk": "мысық", "en": "cat", "tr": "kedi"}


def test_told_in_one_language_asked_in_the_others(web):
    web.tell("Мысық балықты жейді", "kk")
    assert _ask(web, "Kedi ne yiyor?", "tr") == "balık"
    assert _ask(web, "What does the cat eat?", "en") == "fish"
    assert _ask(web, "Что ест кошка?", "ru") == "Кошка ест рыбу."


def test_a_concept_needs_no_russian_word(web):
    web.forget_language("ru")
    web.tell("Дәрігер хатты оқиды", "kk")
    assert _ask(web, "Doktor ne okuyor?", "tr") == "mektup"
    assert web.names[web.node("kk", "дәрігер")].keys() == {"kk", "en", "tr"}


def test_a_name_nobody_explained_is_known_by_its_sound(web):
    web.tell("Айдос кітапты оқиды", "kk")
    assert _ask(web, "Kitabı kim okuyor?", "tr") == "айдос"
    web.tell("Aydos Omsk'ta yaşıyor", "tr")
    assert web.node("tr", "aydos") == web.node("kk", "айдос")
    assert _ask(web, "Айдос қайда тұрады?", "kk") is not None


def test_a_word_that_is_no_name_is_only_likely_the_same_by_sound(web):
    web.tell("Марат видит трактор", "ru")
    assert not web.ask("Кто видит трактор?", "ru").guess
    answer = web.ask("Who sees the tractor?", "en")
    assert (web.say(answer, "en"), answer.guess) == ("марат", True)
    # a first word has a big letter anyway, so there it does not make a name
    web.tell("Марат купил банан", "ru")
    assert web.ask("Бананды кім сатып алды?", "kk").guess


def test_a_stranger_stays_a_stranger(web):
    web.tell("Данияр кітапты оқиды", "kk")
    assert _ask(web, "Murat ne okuyor?", "tr") is None
    assert web.node("tr", "murat") != web.node("kk", "данияр")


def test_a_word_of_two_senses_answers_only_as_likely(web):
    # «көреді» is both «видят» and «смотрят»
    web.tell("Балалар фильмді көреді", "kk")
    answer = web.ask("Что смотрят дети?", "ru")
    assert answer.guess
    assert answer.node == web.node("ru", "фильм")
    assert not web.ask("Что видят дети?", "ru").guess


@pytest.mark.parametrize("name, least", [("seen", 210), ("fresh", 105)])
def test_all_languages_with_all_and_nothing_wrong(bench, taught, name, least):
    world, right = bench.facts(name), 0
    for told in bench.LANGUAGES:
        for asked in bench.LANGUAGES:
            hits, wrong, _ = bench.ask_all(deepcopy(taught), world, told, asked)
            right += hits
            assert not wrong, (told, asked)
    assert right >= least


def test_what_was_never_told_is_not_answered(bench, web):
    assert bench.made_up(web, bench.facts("later")) == 0


def test_letters_are_learned_from_names_not_given():
    sounds = Sounds([("лена", "lena"), ("маша", "masha"), ("дима", "dima"), ("аскар", "askar"),
                     ("марина", "marina"), ("собака", "dog"), ("вода", "water")])
    assert sounds.alike("карина", "karina") > sounds.alike("карина", "water")
    assert Sounds([]).alike("лена", "lena") == float("-inf")


def test_an_empty_web_does_not_break():
    web = ConceptWeb()
    assert web.tell("Мысық балықты жейді", "kk") is None
    assert web.ask("Кто живёт в Омске?", "ru") is None
    web.learn_language("kk", [])
    assert web.read("сәлем", "kk") is None


def test_another_language_is_not_taken_for_a_known_one(web):
    for line in ("Kýr drekkr vatn", "Hundr sér kött", "Maðr etr brauð"):
        assert web.tell(line, "tr") is None
    assert web.told == []


def _in_runes(line):
    """A line of another script letter for letter; runes have no capitals and no case."""
    return "".join(chr(0x10C00 + _LETTERS.index(c)) if c in _LETTERS else c
                   for c in line.casefold())


_LETTERS = "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"


@pytest.fixture(scope="module")
def runic(bench):
    from marks_bench import rows

    web = ConceptWeb()
    head, *lines = rows("phrases.tsv")
    at, said = head.index("kk"), head.index("ru")
    web.learn_language("runes", [(_in_runes(line[at]), line[said]) for line in lines])
    return web


def test_runes_are_read_and_foreign_runes_are_not(runic):
    web = deepcopy(runic)
    assert web.tell(_in_runes("Мысық балықты жейді"), "runes")
    assert _ask(web, "Что ест кошка?", "ru") == "Кошка ест рыбу."
    told = len(web.told)
    for line in ("ᛖᚲ ᚺᛚᛖᚹᚨᚷᚨᛊᛏᛁᛉ ᚺᛟᛚᛏᛁᛃᚨᛉ ᚺᛟᚱᚾᚨ ᛏᚨᚹᛁᛞᛟ",  # the horn of Gallehus
                 _in_runes("хундр сер котт"), _in_runes("мадр етр брауд")):
        assert web.tell(line, "runes") is None  # the letters alone do not make it the language
    assert len(web.told) == told


def test_a_name_in_a_script_without_capitals_is_not_doubted(runic):
    web = deepcopy(runic)
    node = web._new()
    web._heard_as = lambda language, forms: node
    assert web._of("runes", _in_runes("Бауыржан"), "who") == node
    assert not web._by_sound
    web._plain.add(node)  # a thing met with a small letter elsewhere is no name
    web._nodes.clear()
    web._of("runes", _in_runes("Бауыржан"), "who")
    assert web._by_sound


def test_a_forgotten_language_leaves_no_doubts(web):
    web._by_sound |= {("kk", "базар"), ("tr", "pazar")}
    web.forget_language("kk")
    assert web._by_sound == {("tr", "pazar")}


def test_one_known_word_does_not_make_a_foreign_line_the_language(runic):
    web = deepcopy(runic)
    eats = _in_runes("жейді")
    foreign = f"ᛖᚲ ᚺᛚᛖᚹᚨᚷᚨᛊᛏᛁᛉ {eats}"
    assert web.readers["runes"].clause("ᛖᚲ ᚺᛚᛖᚹᚨᚷᚨᛊᛏᛁᛉ ᚺᛟᛚᛏᛁᛃᚨᛉ ᚺᛟᚱᚾᚨ ᛏᚨᚹᛁᛞᛟ") is None
    assert web.readers["runes"].clause(foreign) is None and web.tell(foreign, "runes") is None
    # in its own letters nothing but the words tells: what most of them do not is only likely
    said = web.tell(f"{_in_runes('хундр брод')} {eats}", "runes")
    assert said is None or said.doubt


def test_new_names_and_a_word_in_other_letters_are_no_foreign_line(web):
    for line, language in (("Бауыржан балықты жейді", "kk"), ("Minecraft балықты жейді", "kk"),
                           ("Bauyrzhan balığı yiyor", "tr"), ("Bauyrzhan eats fish", "en")):
        said = web.tell(line, language)
        assert said is not None and not said.doubt, line


def test_not_is_known_from_one_line_and_a_word_of_two_minds_by_its_doings(bench):
    from marks_bench import rows

    from debilgi.language.concept_web import _alive_in_russian

    web = ConceptWeb()
    head, *lines = rows("phrases.tsv")
    second, *states = rows("states.tsv")
    pairs = [(line[head.index("kk")], line[head.index("ru")]) for line in lines]
    said = [(line[second.index("kk")], line[second.index("ru")]) for line in states]
    denied = [pair for pair in said if " не " in pair[1]]
    web.learn_language("kk", [*pairs, *(p for p in said if p not in denied), denied[0]])
    web.weigh("ru", {"плохой": -0.9, "добрый": 0.9}.get)
    signs = {line: [land.sign for land in web.landings(line, "kk")] for line in (
        "Сен жамансың", "Сен жаман емессің", "Сен мейірімді емессің")}
    assert signs == {"Сен жамансың": [-0.9], "Сен жаман емессің": [0.9],
                     "Сен мейірімді емессің": [-0.9]}
    # a name that ends as «to someone» does is still the one who does it, first in its line
    roles = {w: (role, sure) for w, role, sure in web.readers["kk"].roles("Білге хатты жазды")}
    assert roles["Білге"][0] == "who" and roles["Білге"][1] > 0.7
    # the dictionary holds «каган» both as someone and as a thing
    assert _alive_in_russian("каган") is None and _alive_in_russian("враг") is True
