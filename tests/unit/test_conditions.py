"""What is said under a condition is no fact without it (``DEBILGI_THOUGHT_CONDITIONS``)."""

import os
from dataclasses import replace

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import (
    _said_to_speaker,
    conditional,
    extract_meanings,
    moves_on_records,
    read_thoughts,
)

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _answers(told, asked):
    facts = tuple(t for line in told for t in read_thoughts(line, perspective="other"))
    question, = read_thoughts(asked, perspective="other")
    return [realize_thought(replace(thought, clause_kind="statement"))[0].text
            for kind, thought in moves_on_records(question, facts) if kind == "answer"]


@pytest.mark.parametrize("line", [
    "Если идёт дождь, Петя пьёт чай.", "Петя пьёт чай, если идёт дождь.",
    "Когда идёт дождь, Петя пьёт чай.",
    "Если сумма счёта больше миллиона, счёт проверяет юрист."])
def test_what_is_said_under_a_condition_is_no_fact(line):
    thought, = read_thoughts(line, perspective="other")
    assert conditional(thought)
    assert thought.clause_kind == "content"


def test_it_answers_only_with_its_condition():
    line = "Если сумма счёта превышает 1 000 000 тенге, счёт согласует юрист."
    assert _answers([line], "Кто согласует счёт?") == [
        "Юрист согласует счёт, если сумма счёта превышает 1 000 000 тенге."]


def test_a_fact_comes_before_what_holds_only_sometimes():
    assert _answers(["Если сумма превышает миллион, счёт согласует юрист.",
                     "Счёт согласует бухгалтер."], "Кто согласует счёт?") == [
        "Бухгалтер согласует счёт."]


def test_two_conditions_are_both_said():
    assert _answers(["Когда идёт дождь, Петя пьёт чай", "Если жарко, Петя пьёт воду"],
                    "Что пьёт Петя?") == [
        "Петя пьёт чай, когда идёт дождь.", "Петя пьёт воду, если жарко."]


def test_when_of_something_past_tells_what_was():
    assert not any(conditional(t) for t in read_thoughts(
        "Когда пришла Маша, Петя пил чай", perspective="other"))


def test_a_question_with_if_stays_a_question():
    assert not any(conditional(t) for t in read_thoughts(
        "Если Маша придёт, Петя уйдёт?", perspective="user"))


@pytest.mark.parametrize("said, back", [
    ("если я найду деньги", "если ты найдёшь деньги"),
    ("если найду деньги", "если найдёшь деньги"),
    ("если ты придёшь ко мне", "если я приду к тебе"),
    ("если я поеду с тобой", "если ты поедешь со мной"),
    ("когда мой брат спит", "когда твой брат спит")])
def test_a_condition_is_said_back_to_its_speaker(said, back):
    assert _said_to_speaker(said, "user") == back
    assert _said_to_speaker(said, "other") == said


def test_a_line_that_starts_with_if_is_recorded_with_it():
    records = extract_meanings("Если идёт дождь, Петя пьёт чай.", "e1")
    fact = next(r for r in records if r.kind == "fact")
    assert all(conditional(t) for t in fact.conclusions)


def test_a_telling_whose_content_was_not_understood_is_not_kept():
    assert read_thoughts("Довожу до Вашего сведения, что по Договору № 42-П предоплата поступила "
                         "на счёт.", perspective="other") == ()


def test_off_it_is_as_before(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_CONDITIONS")
    assert _answers(["Если идёт дождь, Петя пьёт чай"], "Что пьёт Петя?") == ["Петя пьёт чай."]


@pytest.mark.parametrize("line", [
    "Если честно, Петя любит кошек.", "Если что, Петя любит кошек.",
    "Петя любит кошек, если честно."])
def test_a_way_of_talking_is_no_condition(line):
    (record,) = extract_meanings(line, "e1", perspective="user")
    (thought,) = record.conclusions
    assert (record.kind, thought.clause_kind) == ("fact", "statement")
    assert thought.predicate.lemma == "любить"


def test_a_state_is_a_condition():
    (record,) = extract_meanings("Петя сидит дома, когда холодно.", "e1", perspective="user")
    assert record.conclusions[0].clause_kind == "content"


def test_what_is_said_with_its_condition_is_heard_so(monkeypatch):
    from debilgi.language.communication import heard_issues

    monkeypatch.setenv("DEBILGI_THOUGHT_EAR", "1")
    (_, answer), = _moves(["Если идёт дождь, Петя сидит дома."], "Петя сидит дома?")
    answer = replace(answer, clause_kind="statement")
    assert heard_issues(answer, realize_thought(answer)[0].text) == ()
    # without the condition it says another thing
    bare = replace(answer, dependencies=tuple(
        d for d in answer.dependencies if d.role != "condition"))
    assert heard_issues(bare, "Петя сидит дома, если идёт дождь.") != ()


def _moves(told, asked):
    facts = tuple(t for line in told for t in read_thoughts(line, perspective="other"))
    question, = read_thoughts(asked, perspective="other")
    return moves_on_records(question, facts)
