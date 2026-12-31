"""A line is read past its brackets, and what stood in them is held as not understood."""

import pytest


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def test_a_mark_at_a_word_does_not_empty_the_line():
    from debilgi.language.semantic_graph import read_thoughts

    line = "Имя мастера стало нарицательным для обозначения посредственности"
    bare, marked = read_thoughts(line + "."), read_thoughts(line + "[20].")
    assert bare and [t.predicate.lemma for t in marked] == [t.predicate.lemma for t in bare]


def test_words_in_brackets_are_not_lost():
    from debilgi.language.semantic_graph import _with_brackets_aside

    found = _with_brackets_aside("Вася (брат Пети из Омска) купил хлеб.")
    assert found[0].predicate.lemma == "купить"
    kept = [d.argument.head.surface for d in found[0].dependencies if d.role == "unread"]
    assert "брат" in kept[0]
    assert _with_brackets_aside("Вася купил хлеб.") == ()


def test_a_name_inside_a_line_is_no_doing():
    from debilgi.language.semantic_graph import read_thoughts

    line = ("Возникновение кружка из учеников Франца Рихтера, Леонарда Майера и других "
            "расширяет возможности.")
    who = {d.argument.head.lemma for t in read_thoughts(line) if t.predicate.lemma == "расширять"
           for d in t.dependencies if d.role == "subject"}
    assert who == {"возникновение"}
