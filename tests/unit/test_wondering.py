"""What there is to ask about what was told is learned from people (``DEBILGI_THOUGHT_WONDER``)."""

import os

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.wondering import AskedBook, asked_of, build, heard_asking, wonders

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS",
          "FRAGMENTS", "READING", "WHOLE_LINE", "PARTS", "WONDER")

# six talks of people: they ask where one studies, with whom one lives, which music
_TALK = ("Я учусь.", "Где ты учишься?", "Я учусь в школе.", "Я давно учусь.",
         "Я живу в Омске.", "С кем ты живёшь?", "Я живу с мамой.", "Я живу один.",
         "Какую музыку ты любишь?", "Я люблю музыку.", "Я люблю чай.", "Я люблю читать.",
         "Как ты думаешь, это правда?")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _heard(line):
    return asked_of(line, read_thoughts(line, perspective="other"))


@pytest.fixture(scope="module")
def talks():
    with pytest.MonkeyPatch.context() as patch:
        for name in _FLAGS:
            patch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
        return [[_heard(line) for line in _TALK] for _ in range(6)]


def _asks(line, book):
    return [realize_thought(question)[0].text
            for thought in read_thoughts(line, perspective="user")
            for question, _ in wonders(thought, book)]


def test_the_empty_place_people_ask_for_is_asked(talks):
    book = build(talks)
    assert _asks("Я учусь.", book) == ["Где ты учишься?"]
    assert _asks("Я люблю музыку.", book) == ["Какую музыку ты любишь?"]


def test_a_place_that_was_told_is_not_asked(talks):
    book = build(talks)
    assert _asks("Я учусь в Омске.", book) == []
    assert _asks("Я живу с братом.", book) == []


def test_nothing_is_asked_of_a_doing_nobody_asked_about(talks):
    book = build(talks)
    assert _asks("Я рисую.", book) == []
    assert _asks("Я не учусь.", book) == []


def test_a_question_heard_in_a_few_talks_is_not_peoples_question(talks):
    assert build(talks[:4]).doings == {}


def test_a_question_put_into_another_one_is_not_counted(talks):
    assert _heard("Как ты думаешь, это правда?")[0] == []
    assert "думать" not in build(talks).doings


def test_how_it_goes_is_not_what_is_asked_about():
    told = {"готовить": {"": 10, "manner": 8, "direct_object": 3, "direct_object|manner": 2}}
    asked = [(("готовить", ("direct_object", ("что", "что", "pronoun", ()), None, "accusative")),)]
    book = build([[(asked[0], (), ())]] * 6)
    book = AskedBook(book.doings, {}, told, 6)
    assert _asks("Я хорошо готовлю.", book) == ["Что ты готовишь?"]


def test_the_book_comes_back_as_it_was_saved(talks, tmp_path, monkeypatch):
    book = build(talks)
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    assert heard_asking() is None
    book.save(tmp_path / "book.asks.json")
    assert heard_asking() == book
    monkeypatch.setenv("DEBILGI_THOUGHT_WONDER", "0")
    assert heard_asking() is None
