"""What a thing is of, for and from, and hours told with no word «часов»."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.time_spans import time_spans


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def _tie(line):
    (thought,) = read_thoughts(line, perspective="user")
    held = {d.role: d.argument for d in thought.dependencies}
    return held["subject"].head.lemma, held["topic"].preposition, held["topic"].head.lemma


@pytest.mark.parametrize(("line", "tie"), [
    ("Песня о дожде.", ("песня", "о", "дождь")),
    ("Эта сказка про лису.", ("сказка", "про", "лиса")),
    ("Посылка от бабушки.", ("посылка", "от", "бабушка")),
    ("Ложка из дерева.", ("ложка", "из", "дерево")),
    ("Место для чемодана.", ("место", "для", "чемодан")),
    ("О чём песня?", ("песня", "о", "что")),
    ("От кого посылка?", ("посылка", "от", "кто")),
])
def test_what_a_thing_is_of_and_for(line, tie):
    assert _tie(line) == tie


@pytest.mark.parametrize(("line", "said"), [
    ("Автобус уходит в 8.", ["в 8"]),
    ("Автобус уходит в восемь.", ["в восемь"]),
    ("Музей работает с десяти до пяти.", ["с десяти до пяти"]),
    ("Спектакль начнётся в половине седьмого.", ["в половине седьмого"]),
    ("Лена живёт в 8 квартире.", []),
    ("Он гулял с двумя.", []),
    ("Торт разделили на восемь.", []),
])
def test_an_hour_needs_no_word_for_it(line, said):
    assert [line[a:b] for a, b in time_spans(line)] == said


def test_a_quality_written_small_is_no_name():
    (thought,) = read_thoughts("Эта машина красная.", perspective="user")
    assert {d.role for d in thought.dependencies} == {"subject", "predicate_complement"}


@pytest.mark.parametrize(("line", "held"), [
    ("Мне нужен отпуск.", ("отпуск", "нужный", "ты")),
    ("Бабушке нужны лекарства.", ("лекарство", "нужный", "бабушка")),
    ("Мне понятна задача.", ("задача", "понятный", "ты")),
    ("Кому нужен билет?", ("билет", "нужный", "кто")),
    ("Что нужно соседу?", ("что", "нужный", "сосед")),
    ("Соседу нужно 3 билета.", ("билет", "нужный", "сосед")),
])
def test_what_a_thing_is_to_someone(line, held):
    (thought,) = read_thoughts(line, perspective="user")
    roles = {d.role: d.argument.head.lemma for d in thought.dependencies}
    assert (roles["subject"], roles["predicate_complement"], roles["indirect_object"]) == held


@pytest.mark.parametrize(("line", "said"), [
    ("Бабушке нужны лекарства.", "Бабушке нужны лекарства."),
    ("Мне не нужен отпуск.", "Тебе не нужен отпуск."),
    ("Соседу был нужен билет.", "Соседу был нужен билет."),
])
def test_it_is_said_in_the_form_of_its_thing(line, said):
    (thought,) = read_thoughts(line, perspective="user")
    assert realize_thought(thought)[0].text == said


def test_what_is_needed_with_no_one_agreeing_is_left():
    assert not read_thoughts("Мне нужна билет.", perspective="user")


def test_the_more_the_better_names_no_tool():
    assert not [d for t in read_thoughts("Чем раньше начнём, тем лучше.", perspective="user")
                for d in t.dependencies if d.role == "instrumental"]
    assert read_thoughts("Чем режет мама?", perspective="user")


def test_what_is_asked_beside_the_more_is_kept():
    heard = read_thoughts("Чем больше масса, тем больше сила. От чего зависит сила?", perspective="user")
    assert any(d.argument.preposition == "от" and d.argument.head.lemma == "что" for t in heard
               for d in t.dependencies)
