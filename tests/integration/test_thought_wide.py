"""Wider reading (``DEBILGI_THOUGHT_WIDE``): more of what people actually write is read as
thoughts, and a few old misreadings are gone. Off: the reader reads exactly as before."""

import pytest

from debilgi.language import structured_utterance
from debilgi.language.semantic_graph import parse_proposition, proposition_key, read_thoughts


@pytest.fixture(autouse=True)
def fresh_reading():
    # the readings are memoized by their arguments, not by the flag
    def clear():
        parse_proposition.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def wide(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_WIDE", "1")


def shape(text):
    return [(t.predicate.lemma, [(d.role, d.argument.head.lemma) for d in t.dependencies])
            for t in read_thoughts(text, perspective="other")]


def test_a_zero_copula_before_a_place(wide):
    assert shape("я из России") == [("быть", [("subject", "я"), ("topic", "россия")])]
    assert shape("Петя в Туле") == [("быть", [("subject", "петя"), ("location", "тула")])]


def test_a_zero_copula_before_an_owner_is_the_unsaid_have(wide):
    (said,), (unsaid,) = (read_thoughts(t, perspective="other")
                          for t in ("У меня есть кот", "У меня кот"))
    assert proposition_key(said) == proposition_key(unsaid)


def test_a_word_after_the_subject_says_how_it_is(wide):
    assert shape("Я замужем") == [("быть", [("subject", "я"), ("predicate_complement", "замужем")])]


def test_two_joined_nouns_are_two_thoughts(wide):
    assert shape("Я люблю собак и кошек") == [
        ("любить", [("subject", "я"), ("direct_object", "собака")]),
        ("любить", [("subject", "я"), ("direct_object", "кошка")])]
    assert shape("У меня сын и дочь") == [
        ("быть", [("subject", "сын"), ("topic", "я")]),
        ("быть", [("subject", "дочь"), ("topic", "я")])]


def test_a_noun_joined_to_the_subject_is_not_what_it_is(wide):
    assert ("predicate_complement", "кот") not in [
        dep for _, deps in shape("собака и кот") for dep in deps]


def test_a_name_given_with_zvat(wide):
    assert shape("Меня зовут Олег") == [
        ("называться", [("subject", "я"), ("predicate_complement", "олег")])]
    (asked,) = read_thoughts("Как тебя зовут?", perspective="other")
    assert asked.clause_kind == "question" and asked.focus_role == "predicate_complement"
    assert shape("Брата Оли зовут Петя")[0][1][0] == ("subject", "брат")


def test_a_noun_before_a_name_says_who_the_name_is(wide):
    assert shape("Мой друг Петя живёт в Туле") == [
        ("жить", [("subject", "петя"), ("location", "тула")]),
        ("быть", [("subject", "петя"), ("predicate_complement", "друг")])]


def test_my_before_its_noun_is_no_command(wide):
    assert shape("Мой брат живёт в Туле") == [
        ("жить", [("subject", "брат"), ("location", "тула")])]


def test_misreadings_are_kept_out(wide):
    assert shape("Спасибо за беседу") == []
    assert shape("-- Ты ничего не понимаешь.") == []


def test_flag_off_reads_as_before(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_WIDE", raising=False)
    assert shape("я из России") == []
    assert shape("Меня зовут Олег") == []
    assert shape("Мой брат живёт в Туле") == []


def test_a_line_with_a_name_and_a_question_gives_both(wide):
    assert shape("Я Катя, как тебя зовут?") == [
        ("быть", [("subject", "я"), ("predicate_complement", "катя")]),
        ("называться", [("subject", "ты"), ("predicate_complement", "как")])]


def test_a_thing_with_its_place_is_not_a_thought_about_where_it_is(wide):
    assert shape("островок на башке") == []
