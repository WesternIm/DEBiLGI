"""How it goes with a kind, the nuance beside it, and another sense of the same word."""

from __future__ import annotations

import numpy as np
import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import nuances
from debilgi.language.applied import applied
from debilgi.language.distributional import Embeddings
from debilgi.language.nuances import goes, in_another_sense, leans, sense_of
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.supposing import suppose


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def _read(*lines):
    return [t for line in lines for t in read_thoughts(line, perspective="user")]


def _says(thought) -> str:
    places = {d.role: d.argument.head.lemma for d in thought.dependencies}
    return ("не " if thought.negated else "") + " ".join(
        [places.get("predicate_complement") or thought.predicate.lemma, places["subject"]])


@pytest.mark.parametrize("question, lines, general, nuance", [
    ("Все студенты учатся?", ("Все студенты учатся.", "Витя студент.", "Витя не учится."),
     "учиться студент", ["не учиться витя"]),
    ("Кто такие орлы?", ("Орлы хищники.", "Иногда орлы это лётчики."),
     "хищник орёл", ["лётчик орёл"]),
    ("Орлы летают?", ("Орлы летают.", "Беркут орёл.", "Беркут летает."), None, None),
    ("Орлы летают?", ("Орлы летают.", "Страус не летает."), None, None),
])
def test_the_nuance_stands_beside_how_it_goes(question, lines, general, nuance):
    found = goes(_read(question)[0], _read(*lines))
    if general is None:
        assert found is None
    else:
        assert (_says(found[0]), [_says(t) for t in found[1]]) == (general, nuance)
        assert not any(d.argument.modifiers for d in found[0].dependencies if d.role == "subject")


TEAM = ("Все рыбы плавают.", "Карп рыба.", "Наша команда зовёт себя рыбами.", "Вадим тренер.",
        "Вадим рыба.")


def test_whoever_goes_by_the_name_is_not_what_it_first_names():
    told = tuple(_read(*TEAM))
    assert in_another_sense("рыба", ["рыба", "тренер"], told)
    assert not in_another_sense("рыба", ["рыба"], told)
    assert not in_another_sense("рыба", ["рыба", "тренер"], told[:2])  # no such sense was told of
    assert [_says(t) for t in applied(_read("Карп плавает?")[0], told)] == ["плавать карп"]


def test_two_kinds_against_each_other_settle_nothing():
    told = tuple(_read("Все волки звери.", "Все люди не звери.", "Дима человек.", "Дима волк.",
                       "Рекс волк."))
    assert [_says(t) for t in applied(_read("Дима зверь?")[0], told)
            if "дима" in _says(t)] == []


def test_a_few_it_was_not_so_with_do_not_undo_a_supposition():
    names = ("Олег", "Иван", "Глеб", "Марат", "Денис")
    lines = [line for n in names for line in (f"{n} врач.", f"{n} любит чай.")]
    question = _read("Антон любит чай?")[0]
    one = [*lines, "Антон врач.", "Павел врач.", "Павел не любит чай."]
    found = suppose(question, _read(*one))
    assert len(found.cases) == 5 and len(found.but) == 1 and not found.thought.negated
    many = [*one, "Егор врач.", "Егор не любит чай.", "Тимур врач.", "Тимур не любит чай."]
    assert suppose(question, _read(*many)) is None


LIONS = ("Все львы звери.", "Львы живут в саванне.", "Наш класс зовёт себя львами.",
         "Наш класс сдал экзамен.", "Костя лев.")


@pytest.mark.parametrize("more, sense", [
    ((), (0, False)),                                          # nothing tells
    (("Костя из нашего класса.",), (2, True)),
    (("Костя не из нашего класса.",), (1, True)),
    (("Костя сдал экзамен.",), (2, False)),                    # made out by what is told of him
    (("Костя спит в саванне.",), (1, False)),
    (("Костя сдал экзамен.", "Костя спит в саванне."), (0, False)),
])
def test_the_rest_that_is_told_shows_the_sense(more, sense):
    known = _read(*LIONS, *more)
    one = known[-1].dependencies[0].argument
    assert sense_of(one, "лев", ["лев"], known) == sense


def test_a_word_with_one_sense_needs_no_telling():
    known = _read("Все львы звери.", "Костя лев.")
    assert sense_of(known[-1].dependencies[0].argument, "лев", ["лев"], known) == (1, True)


def test_closeness_learned_from_talk_leans_and_chance_does_not():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(402, 60))
    rows[0] = rows[1] + 0.3 * rows[2]            # «матч» is heard beside «футбол»
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    words = ("матч", "футбол", *(f"w{i}" for i in range(400)))
    token = nuances.NEAR.set(Embeddings(words, rows.astype(np.float32), np.ones(402), 1, ""))
    try:
        assert leans({"матч"}, {"w5", "w6"}, {"футбол"}) == 2
        assert leans({"матч"}, {"футбол"}, {"w5", "w6"}) == 1
        open_ = [leans({f"w{i}"}, {"w5", "w6"}, {"футбол"}) for i in range(100, 200)]
        assert open_.count(0) > 85
    finally:
        nuances.NEAR.reset(token)


@pytest.mark.parametrize("line, who, what", [
    ("Утки это птицы.", "утка", "птица"), ("Утки — птицы.", "утка", "птица"),
    ("Все акулы рыбы.", "акула", "рыба"), ("Вася орёл.", "вася", "орёл"),
])
def test_what_they_are_is_read(line, who, what):
    (thought,) = _read(line)
    assert [d.argument.head.lemma for d in thought.dependencies] == [who, what]


@pytest.mark.parametrize("line", ["Крылья птицы.", "Утки птицы.", "Вася Орёл.", "Сейлор мун?"])
def test_whose_they_are_and_whole_names_tell_no_kind(line):
    assert _read(line) == []


def test_who_is_one_is_not_what_they_are():
    from debilgi.language.generative_planner import _names_one

    question, = _read("Кто тигр?")
    what, who = _read("Все тигры звери.", "Оля тигр.")
    assert _names_one(question, who) and not _names_one(question, what)
