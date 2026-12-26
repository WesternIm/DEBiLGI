"""Reconstructed controls. The source reports give counts but no original test rows."""

from dataclasses import replace

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import who_saw
from debilgi.language.communication import heard_issues, strict_readback
from debilgi.language.semantic_graph import moves_on_records, proposition_key, read_thoughts


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize(
    ("line", "where"),
    [
        ("Мяч в шкафу.", "шкаф"),
        ("Мяч не в шкафу.", None),
        ("Возможно, мяч в шкафу.", None),
        ("Маша положила мяч в шкаф.", "шкаф"),
        ("Маша не положила мяч в шкаф.", None),
        ("Возможно, Маша положила мяч в шкаф.", None),
    ],
)
def test_place(line, where):
    facts = who_saw.story([line])[0].thoughts
    assert facts
    place = who_saw.place_of("мяч", facts)
    assert (place and place.head.lemma) == where


def test_tentative_does_not_displace_observation():
    (question,) = read_thoughts("Где мяч?")
    (original,) = read_thoughts("Мяч в саду.")
    for line in ("Возможно, мяч в шкафу.", "Возможно, мяч не в саду.", "Мяч не в шкафу."):
        (other,) = read_thoughts(line)
        kind, answer = moves_on_records(question, (original, other), single=frozenset())[0]
        assert kind == "answer" and not answer.negated
        assert any(d.argument.head.lemma == "сад" for d in answer.dependencies)
    (denied,) = read_thoughts("Мяч не в саду.")
    assert who_saw.place_of("мяч", (original, denied)) is None
    there = who_saw._There(who_saw.learnt())
    there.goes(original)
    assert there.at
    there.goes(denied)
    assert not there.at


def test_distinct_identity_and_strict_attachment():
    (t,) = read_thoughts("Петя любит Машу.")
    a, b = t.dependencies
    other = replace(a.argument, head=replace(a.argument.head, participant_ref="other"))
    later = replace(t, semantic_time=replace(t.semantic_time, start="later"))
    named = replace(t, dependencies=(replace(a, argument=other), b))
    attached = replace(t, dependencies=(a, replace(b, head=a.role)))
    assert len({proposition_key(x) for x in (t, later, named)}) == 3
    assert proposition_key(t, strict=True) != proposition_key(attached, strict=True)
    assert proposition_key(t) == proposition_key(replace(t, source_event_id="different"))
    assert proposition_key(t, signed=False) == proposition_key(
        replace(t, negated=True), signed=False
    )


@pytest.mark.parametrize("name", ["Маша", "Лена", "Вера", "Рита", "Соня", "Оля", "Ира", "Нина"])
def test_strict_readback(name):
    source = f"{name} читает книгу."
    (t,) = read_thoughts(source, perspective="self")
    assert strict_readback(t, source)
    for line in (
        f"{name} не читает книгу.",
        f"{name} читает книгу?",
        f"{name} читает журнал.",
        f"{name} пишет книгу.",
        "Антон читает книгу.",
        f"{name} читает.",
        f"{name} читает книгу. Петя спит.",
        f"Возможно, {name.lower()} читает книгу.",
        f"{name} читала книгу.",
    ):
        assert heard_issues(t, line, strict=True), line
    assert not strict_readback(t, "")
    assert not strict_readback(t, "???")


def test_coincident_guesses_do_not_make_a_witness():
    story = who_saw.story(["Тимур спрятал флейту в чулан.", "Жанна это видела."])
    question = who_saw.asked("Жанна знает, где флейта?")
    known = who_saw.known_to(question, story, who_saw.learnt())
    assert known.witnessed and known.right
    assert not replace(known, witnessed=False).right
    unsure = who_saw.story(["Возможно, Тимур спрятал флейту в чулан.", "Жанна это видела."])
    assert not who_saw.known_to(question, unsure, who_saw.learnt()).right
