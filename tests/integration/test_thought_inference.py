"""Answers on records about someone else, on up to three records (``DEBILGI_THOUGHT_INFERENCE``,
with ``DEBILGI_THOUGHT_LANGUAGE``): «брат Оли» is read as one person, a question is answered
from the records that hold it, a step only the other speaker holds is asked of them with the
records it rests on, records that disagree are said as a dispute, a yes/no question is set right
by a record that holds something else, and nothing is guessed."""

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import (
    answer_on_records,
    moves_on_records,
    read_thoughts,
    respond_on_records,
)


@pytest.fixture
def inference(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")


def read(text):
    found = read_thoughts(text, perspective="other")
    assert len(found) == 1, text
    return found[0]


def said(thought):
    return realize_thought(thought, limit=1)[0].text


def facts(*lines):
    return tuple(read(line) for line in lines)


def test_a_possessor_is_part_of_the_person(inference):
    question = read("Где живёт брат Оли?")
    subject = next(d.argument for d in question.dependencies if d.role == "subject")
    assert subject.head.lemma == "брат"
    assert [m.lemma for m in subject.postmodifiers] == ["оля"]
    assert question.focus_role == "location"
    assert {d.role for d in question.dependencies} == {"subject", "location"}


@pytest.mark.parametrize("line", ["Петя — брат Кати.", "Брат Кости — Миша.", "Дочь Кати — Ира."])
def test_an_identity_reads_with_a_capitalized_name(inference, line):
    thought = read(line)
    assert thought.predicate_class == "copular"
    assert {d.role for d in thought.dependencies} == {"subject", "predicate_complement"}
    assert sum(bool(d.argument.postmodifiers) for d in thought.dependencies) == 1


def test_a_name_inside_a_sentence_is_not_a_common_word(inference):
    assert said(read("Где живёт Света?")) == "Где Света живёт?"
    assert said(read("Света живёт в Туле.")) == "Света живёт в Туле."


def test_one_step(inference):
    kind, answer = answer_on_records(read("Где живёт Петя?"),
                                     facts("Оля любит чай.", "Петя живёт в Алматы."))
    assert kind == "answer"
    assert said(answer) == "Петя живёт в Алматы."


def test_two_steps_make_a_new_thought(inference):
    kind, answer = answer_on_records(
        read("Где живёт брат Оли?"),
        facts("Петя — брат Оли.", "Иван живёт в Москве.", "Петя живёт в Алматы."))
    assert kind == "answer"
    assert said(answer) == "Брат Оли живёт в Алматы."
    assert sum(e.startswith("answer_on:") for e in answer.evidence) == 2


def test_the_missing_step_is_asked(inference):
    kind, asked = answer_on_records(read("Кем работает брат Оли?"), facts("Петя — брат Оли."))
    assert kind == "ask"
    assert said(asked) == "Кем Петя работает?"


@pytest.mark.parametrize("lines", [
    ("Оля живёт в Казани.",),  # the same verb, about someone else
    ("Петя — врач.", "Врач живёт в Москве."),  # what Петя is says nothing of who «врач» is
])
def test_nothing_is_guessed(inference, lines):
    kind, thought = answer_on_records(read("Где живёт брат Оли?"), facts(*lines))
    assert kind == "unknown"
    assert "unknown:records" in thought.evidence


def test_two_agents_answer_by_asking_each_other(inference):
    question = read("Где живёт брат Оли?")
    holds_who = facts("Петя — брат Оли.")
    holds_where = facts("Петя живёт в Алматы.")
    first = respond_on_records((question,), holds_who)
    assert [(kind, said(t)) for kind, t in first] == [("ask", "Где Петя живёт?"),
                                                      ("step", "Петя брат Оли.")]
    second = respond_on_records((first[0][1],), holds_where)
    assert [kind for kind, _ in second] == ["answer"]
    third = respond_on_records((question,), holds_who, said=tuple(t for _, t in first),
                               hearsay=(second[0][1],))
    assert [(kind, said(t)) for kind, t in third] == [("answer", "Брат Оли живёт в Алматы.")]


def test_a_question_is_not_put_back_to_its_asker(inference):
    question, asked = read("Где живёт брат Оли?"), read("Где живёт Петя?")
    moves = respond_on_records((asked, question), facts("Петя — брат Оли."))
    assert all(said(t) != "Где брат Оли живёт?" for kind, t in moves if kind == "ask")


def test_three_records_make_one_answer(inference):
    kind, answer = answer_on_records(
        read("Где живёт брат подруги Иры?"),
        facts("Петя — брат Оли.", "Оля — подруга Иры.", "Петя живёт в Алматы.",
              "Брат Иры живёт в Омске."))
    assert kind == "answer"
    assert said(answer) == "Брат подруги Иры живёт в Алматы."
    assert sum(e.startswith("answer_on:") for e in answer.evidence) == 3


def test_a_possessor_is_put_in_its_place(inference):
    kind, asked = answer_on_records(read("Где живёт брат подруги Иры?"),
                                    facts("Оля — подруга Иры."))
    assert kind == "ask"
    assert said(asked) == "Где брат Оли живёт?"


def test_a_missing_middle_step_is_not_guessed(inference):
    kind, _ = answer_on_records(
        read("Где живёт брат подруги Иры?"),
        facts("Петя — брат Оли.", "Оля — подруга Кати.", "Петя живёт в Алматы."))
    assert kind != "answer"


def test_records_that_disagree_are_both_said(inference):
    moves = moves_on_records(read("Кем работает дочь Наташи?"),
                             facts("Дочь Наташи — Катя.", "Катя работает водителем.",
                                   "Катя работает учителем."))
    disputed = [said(t) for kind, t in moves if kind == "conflict"]
    assert sorted(disputed) == ["Дочь Наташи работает водителем.",
                                "Дочь Наташи работает учителем."]
    assert [said(t) for kind, t in moves if kind == "step"] == ["Дочь Наташи Катя."]
    assert not any(kind == "answer" for kind, _ in moves)


def test_one_answer_by_two_ways_is_no_dispute(inference):
    moves = moves_on_records(read("Где живёт брат Оли?"),
                             facts("Петя — брат Оли.", "Петя живёт в Алматы.",
                                   "Брат Оли живёт в Алматы."))
    assert [kind for kind, _ in moves][0] == "answer"


@pytest.mark.parametrize(("question", "line", "answer"), [
    ("Живёт ли брат Оли в Москве?", "Петя живёт в Москве.", "Брат Оли живёт в Москве."),
    ("Любит ли брат Оли футбол?", "Петя не любит футбол.", "Брат Оли не любит футбол."),
    ("Работает ли брат Оли врачом?", "Петя работает поваром.", "Брат Оли работает поваром."),
])
def test_a_yes_no_question(inference, question, line, answer):
    kind, made = answer_on_records(read(question), facts("Петя — брат Оли.", line))
    assert kind == "answer"
    assert said(made) == answer


def test_a_yes_no_question_about_someone_else_is_not_answered(inference):
    kind, _ = answer_on_records(read("Любит ли брат Оли футбол?"),
                                facts("Петя — брат Оли.", "Оля любит футбол."))
    assert kind != "answer"


@pytest.mark.parametrize(("text", "subject", "obj"), [
    ("Любит ли дочь Вани чай?", "дочь", "чай"),
    ("Любит ли отец Лены кофе?", "отец", "кофе"),
    ("Работает ли сестра Олега врачом?", "сестра", "врач"),
    ("Дочь Димы любит футбол?", "дочь", "футбол"),
])
def test_a_yes_no_question_reads_who_and_what(inference, text, subject, obj):
    thought = read(text)
    roles = {d.role: d.argument.head.lemma for d in thought.dependencies}
    assert (roles["subject"], roles["direct_object"]) == (subject, obj)
    assert thought.focus_role is None


def test_a_possessor_that_could_be_a_verb(inference):
    subject = next(d.argument for d in read("Где живёт сын матери Наташи?").dependencies
                   if d.role == "subject")
    assert [m.lemma for m in subject.postmodifiers] == ["мать", "наташа"]


def test_a_name_with_its_own_cases_comes_first(inference):
    subject = next(d.argument for d in read("Дочь Ани — Наташа.").dependencies
                   if d.role == "subject")
    assert [m.lemma for m in subject.postmodifiers] == ["аня"]


@pytest.mark.parametrize("line", ["Ксюша — дочь Вадима.", "Ксюша — не дочь Вадима."])
def test_a_name_that_is_also_anothers_genitive_is_whose_after_a_noun(inference, line):
    complement = next(d.argument for d in read(line).dependencies
                      if d.role == "predicate_complement")
    assert complement.head.lemma == "дочь"
    assert [m.lemma for m in complement.postmodifiers] == ["вадим"]


def test_a_name_said_beside_what_he_is_stays_himself(inference):
    thought = read("У Оли есть брат Вадим.")
    assert {(d.role, d.argument.head.lemma) for d in thought.dependencies} == {
        ("subject", "вадим"), ("predicate_complement", "брат")}


def test_four_records_make_one_answer(inference):
    kind, answer = answer_on_records(
        read("Где живёт брат подруги сестры Иры?"),
        facts("Петя — брат Оли.", "Оля — подруга Лены.", "Лена — сестра Иры.",
              "Петя живёт в Алматы."))
    assert kind == "answer"
    assert said(answer) == "Брат подруги сестры Иры живёт в Алматы."


def test_one_had_with_a_name_is_who_he_is(inference):
    assert said(read("У Оли есть брат Петя.")) == "Петя брат Оли."
    assert read("У Оли есть кошка.").predicate_class == "lexical"


def test_what_was_so_before_is_no_answer_now(inference):
    question = read("Где живёт брат Оли?")
    kind, _ = answer_on_records(question, facts("Петя — брат Оли.", "Раньше Петя жил в Москве."))
    assert kind != "answer"
    kind, answer = answer_on_records(question, facts(
        "Петя — брат Оли.", "Петя жил в Москве.", "Теперь Петя живёт в Казани."))
    assert (kind, said(answer)) == ("answer", "Брат Оли живёт в Казани.")


def test_a_yes_no_question_is_set_right_by_what_is_so_now(inference):
    kind, answer = answer_on_records(
        read("Живёт ли брат Оли в Москве?"),
        facts("Петя — брат Оли.", "Петя жил в Москве.", "Сейчас Петя живёт в Казани."))
    assert (kind, said(answer)) == ("answer", "Брат Оли живёт в Казани.")


def test_the_asked_word_may_modify_the_thing_asked(inference):
    question = read("В каком городе живёт брат Оли?")
    assert question.focus_role == "location"
    kind, answer = answer_on_records(question, facts("Петя — брат Оли.", "Петя живёт в Омске."))
    assert (kind, said(answer)) == ("answer", "Брат Оли живёт в Омске.")


def test_the_object_left_without_a_place(inference):
    roles = {d.role: d.argument.head.lemma
             for d in read("Любит ли дочь Светы музыку?").dependencies}
    assert (roles["subject"], roles["direct_object"]) == ("дочь", "музыка")


def test_flag_off_keeps_the_old_reading(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_INFERENCE", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_PARTS", raising=False)  # keeps whose they are by itself
    question = read_thoughts("Где живёт брат Оли?", perspective="other")
    assert all(not d.argument.postmodifiers for t in question for d in t.dependencies)
    assert respond_on_records(question, facts_off("Петя живёт в Алматы.")) == ()


def facts_off(*lines):
    return tuple(t for line in lines for t in read_thoughts(line, perspective="other"))
