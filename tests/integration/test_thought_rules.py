"""Rules learned from what people said (``DEBILGI_THOUGHT_RULES``, with
``DEBILGI_THOUGHT_INFERENCE``): someone says a thing the records held only in parts, and the
shape of those records with their names taken out is a rule; one person is one vote, a rule
people confirmed answers, one they have not only guesses, and nothing of it is written by
hand."""

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.proposition_memory import learned_rules
from debilgi.language.semantic_graph import (
    induce_rules,
    moves_on_records,
    read_thoughts,
    respond_on_records,
)


@pytest.fixture
def rules_on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_RULES", "1")


def read(text):
    found = read_thoughts(text, perspective="other")
    assert len(found) == 1, text
    return found[0]


def said(thought):
    return realize_thought(thought, limit=1)[0].text


def facts(*lines):
    return tuple(read(line) for line in lines)


SON = [("p1", "2026-12-01", ("Серёжа — брат Веры.", "Вера — дочь Бори."), "Серёжа — сын Бори."),
       ("p2", "2026-12-01", ("Рома — брат Юли.", "Юля — дочь Гали."), "Рома — сын Гали."),
       ("p3", "2026-12-02", ("Егор — брат Нины.", "Нина — дочь Веры."), "Егор — сын Веры.")]


def learn(cases):
    rows = []
    for index, (person, day, held, words) in enumerate(cases):
        fact = read(words)
        for rule, names in induce_rules(fact, facts(*held)):
            rows.append({"rule": rule, "names": names, "actor_id": person,
                         "observed_at": f"{day}T12:00:00+00:00", "source_event_id": f"e{index}",
                         "source": "test", "polarity": -1 if fact.negated else 1})
    return learned_rules(rows)


def test_a_rule_is_the_shape_of_the_records_without_their_names(rules_on):
    found = induce_rules(read("Серёжа — сын Бори."),
                         facts("Серёжа — брат Веры.", "Вера — дочь Бори.", "Серёжа любит чай."))
    assert len(found) == 1
    rule, names = found[0]
    assert [n.lemma for n in names] == ["боря", "серёжа", "вера"]
    assert [said(p) for p in rule.premises] == ["@2 брат @3.", "@3 дочь @1."]
    assert said(rule.conclusion) == "@2 сын @1."


def test_nothing_is_learned_from_what_the_records_already_give(rules_on):
    assert induce_rules(read("Петя живёт в Туле."), facts("Петя живёт в Туле.")) == ()
    assert induce_rules(read("Брат Оли живёт в Туле."),
                        facts("Петя — брат Оли.", "Петя живёт в Туле.")) == ()
    assert induce_rules(read("Петя любит чай."), facts("Оля любит чай.")) == ()


def test_two_records_that_share_no_name_make_no_rule(rules_on):
    assert induce_rules(read("Петя — сын Кати."),
                        facts("Петя любит чай.", "Оля — дочь Кати.")) == ()


def test_three_people_confirm_a_rule(rules_on):
    (rule,) = learn(SON)
    assert rule.confirmed and rule.support == 3


def test_one_person_is_one_vote(rules_on):
    cases = [("p1", "2026-12-01", held, words) for _, _, held, words in SON * 2]
    (rule,) = learn(cases)
    assert not rule.confirmed


def test_a_rule_people_deny_is_no_rule(rules_on):
    denied = [("p4", "2026-12-02", ("Дима — брат Иры.", "Ира — дочь Светы."),
               "Дима — не сын Светы.")]
    assert learn(SON + denied) == ()


def test_a_confirmed_rule_makes_a_step(rules_on):
    rules = learn(SON)
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон живёт в Омске.")
    moves = moves_on_records(read("Где живёт сын Наташи?"), records, rules=rules)
    assert moves[0][0] == "answer"
    assert said(moves[0][1]) == "Сын Наташи живёт в Омске."


def test_a_rule_not_confirmed_only_guesses(rules_on):
    rules = learn(SON[:1])
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон живёт в Омске.")
    kind, thought = moves_on_records(read("Где живёт сын Наташи?"), records, rules=rules)[0]
    assert kind == "guess"
    assert "guess" in thought.evidence


def test_a_guess_heard_stays_a_guess(rules_on):
    rules = learn(SON[:1])
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон живёт в Омске.")
    _, guess = moves_on_records(read("Где живёт сын Наташи?"), records, rules=rules)[0]
    kind, _ = moves_on_records(read("Где живёт сын Наташи?"), (guess,))[0]
    assert kind == "guess"


def test_a_name_of_a_gender_never_seen_only_guesses(rules_on):
    rows = []
    for index, name in enumerate(("Маша", "Нина", "Юля")):
        fact = read(f"{name} работает в больнице.")
        for rule, names in induce_rules(fact, facts(f"{name} работает врачом.")):
            rows.append({"rule": rule, "names": names, "actor_id": f"p{index}",
                         "observed_at": f"2026-12-0{index + 1}", "source_event_id": f"e{index}",
                         "source": "test", "polarity": 1})
    rules = learned_rules(rows)
    assert rules[0].confirmed
    question = read("Где работает Юля?")
    assert moves_on_records(question, facts("Юля работает врачом."), rules=rules)[0][0] == "answer"
    question = read("Где работает Олег?")
    assert moves_on_records(question, facts("Олег работает врачом."), rules=rules)[0][0] == "guess"


def test_a_record_comes_before_a_rule(rules_on):
    rules = learn(SON)
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Миша — сын Наташи.",
                    "Миша живёт в Туле.", "Антон живёт в Омске.")
    moves = moves_on_records(read("Где живёт сын Наташи?"), records, rules=rules)
    assert [said(t) for k, t in moves if k == "answer"] == ["Сын Наташи живёт в Туле."]


def test_what_a_record_denies_no_rule_gives(rules_on):
    rules = learn(SON)
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон — не сын Наташи.")
    kind, _ = moves_on_records(read("Антон — сын Наташи?"), records, rules=rules)[0]
    assert kind == "answer"
    assert moves_on_records(read("Антон — сын Наташи?"), records, rules=rules)[0][1].negated


def test_flag_off_the_rules_are_not_used(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_RULES", "1")
    rules = learn(SON)
    monkeypatch.delenv("DEBILGI_THOUGHT_RULES")
    records = facts("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон живёт в Омске.")
    moves = respond_on_records((read("Где живёт сын Наташи?"),), records, rules=rules)
    assert [k for k, _ in moves] == ["unknown"]
