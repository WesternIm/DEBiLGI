"""Thoughts as objects (``DEBILGI_THOUGHT_BELIEFS``): «Вася думает, что Тимур врёт» is Вася's
thought, held in the web as a node of its own, never the agent's fact; the agent's own view of
it is a thought too. Nothing of it rests on a word list."""

import pytest

from debilgi.language import held_thoughts as ht
from debilgi.language.semantic_graph import moves_on_records, read_thoughts

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE")
TALK = ("Вася думает, что Тимур врёт", "Петя думает, что Тимур говорит правду",
        "Тимур говорит, что Вася ошибается")


@pytest.fixture
def flags(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_BELIEFS", "1")
    return monkeypatch


def read(*lines):
    return tuple(t for line in lines for t in read_thoughts(line, perspective="other"))


def one(line):
    return read_thoughts(line, perspective="other")[0]


def test_the_held_clause_is_a_node_of_its_own_and_only_a_content(flags):
    holding, content = read("Вася думает, что Тимур врёт")
    assert holding.clause_kind == "statement" and holding.predicate.lemma == "думать"
    node = next(d.argument.head.lemma for d in holding.dependencies if d.role == "content")
    assert ht.is_node(node) and node == ht.node_of(content)
    assert content.clause_kind == "content" and content.predicate.lemma == "врать"
    assert ht.asserted((holding, content)) == (holding,)


def test_a_thought_may_hold_a_thought_that_holds_one(flags):
    me, vasya, masha = read("Я думаю, что Вася считает, что Маша его любит")
    assert [t.clause_kind for t in (me, vasya, masha)] == ["statement", "content", "content"]
    held = {h.holder: h.content.predicate.lemma for h in ht.holdings((me, vasya, masha))}
    assert held == {"я": "считать", "вася": "любить"}


def test_what_someone_thinks_is_not_the_agents_fact(flags):
    moves = moves_on_records(one("врёт ли Тимур?"), read(*TALK))
    assert moves[0][0] == "unknown"
    kind, view = moves[1]
    assert kind == "view" and view.predicate.lemma == "знать" and view.negated
    assert "held_by:вася" in view.evidence


def test_what_someone_thinks_is_found_by_who_and_by_what_doing(flags):
    ((kind, content),) = moves_on_records(one("что думает Вася?"), read(*TALK))
    assert kind == "held" and content.predicate.lemma == "врать"
    assert {"held_by:вася", "attitude:думать"} <= set(content.evidence)


def test_the_agents_own_view_keeps_who_holds_what_apart(flags):
    told = read(*TALK, "Оля думает, что Тимур не врёт", "Ира не думает, что Тимур врёт")
    view = ht.own_view(one("Тимур врёт"), told)
    assert view.stance == "unknown"
    assert [h.holder for h in view.held_for] == ["вася"]
    assert {h.holder for h in view.held_against} == {"оля", "ира"}
    # Тимур's own word is about one who holds the thought: it is kept beside it
    assert [(h.holder, h.content.predicate.lemma) for h in view.about_holders] == [
        ("тимур", "ошибаться")]
    # «говорит правду» is not taken for «не врёт»: what the words mean is not known to it
    assert "петя" not in {h.holder for h in (*view.held_for, *view.held_against)}


def test_only_a_word_told_as_so_makes_it_known(flags):
    view = ht.own_view(one("Тимур врёт"), read(*TALK, "Тимур врёт"))
    assert view.stance == "known" and [h.holder for h in view.held_for] == ["вася"]


def test_off_each_clause_is_a_flat_thought_as_before(flags):
    flags.delenv("DEBILGI_THOUGHT_BELIEFS")
    thoughts = read("Вася думает, что Тимур врёт")
    assert [(t.clause_kind, t.predicate.lemma) for t in thoughts] == [
        ("statement", "думать"), ("statement", "врать")]
