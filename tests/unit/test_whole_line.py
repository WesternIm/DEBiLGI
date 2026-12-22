"""The readings of a clause are weighed together: who does, what is done to, whose it is."""

import os

import pytest

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "ROLES", "READING", "WHOLE_LINE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _roles(line):
    (thought,) = read_thoughts(line, perspective="other")
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


@pytest.mark.parametrize("line, who, what", [
    ("Петрова проверила акт", "петрова", "акт"),
    ("Договор подписала Смирнова", "смирнова", "договор"),
    ("Орлова уволила Лебедева", "орлова", "лебедев"),
    ("Суп сварила мать", "мать", "суп"),
    ("Собаку сбил автобус", "автобус", "собака"),
    ("Кто варит суп?", "кто", "суп"),
    ("Кого убил Ильтериш?", "ильтериш", "кто"),
    ("Что пьёт лошадь?", "лошадь", "что"),
    ("Бухгалтер Омеги закрыл счёт", "бухгалтер", "счёт"),
])
def test_who_does_and_what_is_done_to(line, who, what):
    roles = _roles(line)
    assert (roles["subject"], roles["direct_object"]) == (who, what)


@pytest.mark.parametrize("line, word, lemma, case", [
    ("Орлов — директор Омеги", "омеги", "омега", "genitive"),
    ("Бумын сидел в Отюкене", "бумын", "бумын", "nominative"),
    ("Оплату не производят без подписи директора", "директора", "директор", "genitive"),
    ("видел котов?", "котов", "кот", "accusative"),
    ("фепы живут в норах", "фепы", "феп", "nominative"),
])
def test_a_form_is_read_as_its_line_needs(line, word, lemma, case):
    sentence = DEFAULT_MORPHOLOGY.analyze_sentence(line)
    reading = sentence.readings[[t.casefold() for t in sentence.tokens].index(word)]
    assert (reading.lemma, reading.case) == (lemma, case)


def test_a_womans_surname_is_said_in_its_own_forms():
    assert DEFAULT_MORPHOLOGY.inflect("петрова", case="accusative") == "петрову"
    assert DEFAULT_MORPHOLOGY.inflect("петрова", case="dative") == "петровой"


def test_off_each_word_is_read_by_itself(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_WHOLE_LINE", "0")
    assert read_thoughts("Петрова проверила акт", perspective="other") == ()


def test_who_is_whose_is_asked_and_answered():
    from debilgi.language.productive_nlg import realize_thought
    from debilgi.language.semantic_graph import moves_on_records

    facts = (*read_thoughts("Петя — брат Оли.", perspective="other"),
             *read_thoughts("Орлов — директор Омеги.", perspective="other"))

    def answers(line):
        (question,) = read_thoughts(line, perspective="other")
        return [(kind, realize_thought(t)[0].text)
                for kind, t in moves_on_records(question, facts) if kind != "step"]

    assert answers("Кто брат Оли?") == [("answer", "Петя брат Оли.")]
    assert answers("Кто директор Омеги?") == [("answer", "Орлов директор омеги.")]
    assert answers("Кто брат Иры?")[0][0] == "unknown"
    # «брата Оли» is whose brother, not a brother called Оля
    assert read_thoughts("Как зовут брата Оли?", perspective="other") == ()


def test_who_someone_is_may_be_said_as_the_answer():
    from dataclasses import replace

    from debilgi.language.communication import MessagePlan, plan_issues, reader_goal
    from debilgi.language.semantic_graph import moves_on_records
    from debilgi.language.structured_utterance import analyze_structured_utterance

    facts = read_thoughts("Петя — брат Оли.", perspective="other")
    line = "Кто брат Оли?"
    (question,) = read_thoughts(line, perspective="other")
    goal = reader_goal(analyze_structured_utterance(line))
    answer = replace(moves_on_records(question, facts)[0][1], clause_kind="statement")
    assert plan_issues(MessagePlan(goal, answer)) == ()
    # the same words with nothing they were compared with are still held back
    unproved = replace(answer, evidence=())
    assert plan_issues(MessagePlan(goal, unproved)) != ()


def test_a_doing_that_takes_nothing_is_told_where_or_how():
    (thought,) = read_thoughts("Петя сидит дома.", perspective="other")
    assert [(d.role, d.argument.head.lemma) for d in thought.dependencies] == [
        ("subject", "петя"), ("manner", "дома")]
    (thought,) = read_thoughts("Петя строит дома.", perspective="other")
    assert thought.dependencies[1].role == "direct_object"
