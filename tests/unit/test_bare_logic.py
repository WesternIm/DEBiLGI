"""New words taken through the whole line, «или», and what goes against the told."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.own_talk import knowing
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import conditional, hedged, moves_on_records, read_thoughts

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "logic_bench.py"


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def _roles(line: str) -> dict[str, str]:
    thought, = read_thoughts(line)
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


def _answers(told: list[str], asked: str) -> list[str]:
    said = []
    with knowing(told):
        facts = tuple(t for line in told for t in read_thoughts(line))
        for question in read_thoughts(asked):
            for kind, thought in moves_on_records(question, facts, single=frozenset()):
                if kind == "guess":
                    thought = hedged(thought, (("наверное", 3),))
                if kind in {"answer", "guess"} and (surfaces := realize_thought(thought)):
                    said.append(surfaces[0].text.casefold())
    return said


@pytest.mark.parametrize("line, roles", [
    ("Все манпоки любят балпыху.", {"subject": "манпок", "direct_object": "балпыха"}),
    ("Рулас это манпок.", {"subject": "рулас", "predicate_complement": "манпок"}),
    ("Все гамганы дышат.", {"subject": "гамган"}),
    ("Момрис выше Занзама.", {
        "subject": "момрис", "predicate_complement": "высокий", "comparison": "занзам"}),
    ("Барсик кот.", {"subject": "барсик", "predicate_complement": "кот"}),
])
def test_a_new_word_is_taken_as_the_line_holds_together(line, roles) -> None:
    assert _roles(line) == roles


@pytest.mark.parametrize("line", [
    "фепы мируют дрюки", "Понедельник пятница.", "сим карта", "@ann спасибо роднулька",
])
def test_what_does_not_hold_together_is_left(line) -> None:
    assert read_thoughts(line) == ()


def test_a_counted_new_word_shows_its_form() -> None:
    assert _roles("Сорвис отдал 2 зилшихи.")["direct_object"] == "зилшиха"


@pytest.mark.parametrize("word, case, form", [
    ("молвом", "prepositional", "молвоме"), ("гилнам", "genitive", "гилнама"),
])
def test_a_new_word_changes_as_known_ones_do(word, case, form) -> None:
    assert DEFAULT_MORPHOLOGY.inflect(word, case=case, number="singular") == form


@pytest.mark.parametrize("told, asked, answer", [
    (["Ни один кит не лает.", "Рекс это кит."], "Рекс лает?", "рекс не лает."),
    (["Каждый ученик сдал зачёт.", "Глеб ученик."], "Глеб сдал зачёт?", "глеб сдал зачёт."),
    (["Глеб в театре или в парке.", "Глеб не в театре."], "Где Глеб?", "глеб в парке."),
    (["Глеб пьёт сок или воду.", "Глеб не пьёт сок."], "Что пьёт Глеб?", "глеб пьёт воду."),
    (["Либо Глеб спит, либо Егор спит.", "Глеб не спит."], "Егор спит?", "егор спит."),
    (["Если Глеб спит, то лампа не горит.", "Лампа горит."], "Глеб спит?", "глеб не спит."),
    (["Все киты дышат.", "Моби не дышит."], "Моби это кит?", "моби не кит."),
    (["Глеб выше Егора.", "Егор выше Ильи."], "Кто самый низкий?",
     "наверное, илья самый низкий."),
    (["Глеб старше Егора.", "Илья младше Егора."], "Глеб старше Ильи?", "глеб старше ильи."),
])
def test_what_follows_is_worked_out(told, asked, answer) -> None:
    assert answer in _answers(told, asked)


@pytest.mark.parametrize("told, asked", [
    (["Если Глеб спит, то лампа горит.", "Лампа горит."], "Глеб спит?"),
    (["Все киты дышат.", "Моби дышит."], "Моби это кит?"),
    (["Один кит не дышит.", "Моби это кит."], "Моби дышит?"),
    (["Глеб в театре или в парке."], "Глеб в театре?"),
    (["Некоторые киты спят.", "Моби это кит."], "Моби спит?"),
])
def test_what_does_not_follow_is_not_claimed(told, asked) -> None:
    assert not [a for a in _answers(told, asked) if "если" not in a and "наверное" not in a]


def test_the_words_of_the_bench_are_new_and_its_judge_is_strict() -> None:
    spec = importlib.util.spec_from_file_location("logic_bench", BENCH)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    said = bench.words(random.Random(5), True)
    assert not any(DEFAULT_MORPHOLOGY.knows(w) for w in said.values())
    assert bench.filled("Все {A:мн} спят. {N} это {A}.", {"A": "кот", "N": "Глеб"}) == (
        "Все коты спят. Глеб это кот.")
    assert bench.judged("Глеб спит.", "нет") == "wrong"
    assert bench.judged("Я не знаю.", "не знаю") == "right"
    assert bench.judged("Глеб не спит.", "не знаю") == "wrong"
    assert bench.judged(None, "да") == "unknown"


@pytest.mark.parametrize("line, gender", [("Мурка серая.", "feminine"), ("Мурка серый.", "masculine")])
def test_a_name_taught_still_takes_the_gender_told_of_it(line, gender):
    with knowing(("Мурка спит.",)):
        (thought,) = read_thoughts(line, perspective="other")
    who = next(d.argument.head for d in thought.dependencies if d.role == "subject")
    assert dict(who.features)["gender"] == gender


@pytest.mark.parametrize("word", ["iPhone", "5000", "kvass"])
def test_only_words_in_ones_own_letters_take_ones_own_ends(word):
    assert not (DEFAULT_MORPHOLOGY.inflect(word, case="genitive", number="singular") or "").endswith(
        "а")


def test_to_be_free_to_do_either_is_no_condition():
    assert not any(conditional(t) for t in read_thoughts("Маша может петь или читать."))
