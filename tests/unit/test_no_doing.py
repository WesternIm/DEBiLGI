"""What a thing is of, for and from, and hours told with no word «часов»."""

import pytest

from debilgi.config import THOUGHT_FLAGS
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
