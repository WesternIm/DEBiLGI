"""Commas nobody put are put back for the reading alone."""

import pytest

from debilgi.language import commas


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def test_they_stand_where_people_put_them():
    assert commas.put_back("Маша сказала что Петя купил новый дом.") == (
        "Маша сказала, что Петя купил новый дом.")


@pytest.mark.parametrize("line", [
    "Петя купил новый дом в большом городе.", "Кот спит.", "Маша сказала, что Петя купил дом.",
    "Сын — врач и отец двоих детей."])
def test_a_line_that_needs_none_stays(line):
    assert commas.put_back(line) == line


def test_the_thought_is_the_same_without_them():
    from debilgi.language.semantic_graph import read_thoughts

    def told(line):
        return {(t.predicate.lemma, d.role, d.argument.head.lemma) for t in read_thoughts(line)
                for d in t.dependencies}

    line = "Маша сказала, что Петя купил новый дом."
    assert told(line) and told(line) == told(line.replace(",", ""))


@pytest.mark.parametrize("word, meant", [
    ("прделожил", "предложить"), ("выпутсила", "выпустить"),
    ("воркер", "воркер"), ("кринж", "кринж")])
def test_letters_out_of_place(word, meant):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    assert DEFAULT_MORPHOLOGY.parse_word(word)[0].lemma == meant


@pytest.mark.parametrize("word", ["винда", "пикча", "репак"])
def test_a_short_word_of_chats_is_left_as_it_is(word):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    assert DEFAULT_MORPHOLOGY.parse_word(word)[0].corrected_form is None
