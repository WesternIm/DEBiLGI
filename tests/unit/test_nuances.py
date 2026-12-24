"""How it goes with a kind, the nuance beside it, and another sense of the same word."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.applied import applied
from debilgi.language.nuances import goes, in_another_sense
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
