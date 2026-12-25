"""A line in another language is read into the same thought as a Russian one."""

import pytest

from debilgi.language import tongues
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path):
    from debilgi.config import THOUGHT_FLAGS
    from debilgi.language import distributional

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setattr(distributional, "ready_book", lambda name: (
        distributional._ROOT / "books" / name))


def said(line):
    (thought,) = read_thoughts(line)
    return thought.negated, thought.predicate.lemma, {
        d.role: d.argument.head.lemma for d in thought.dependencies}


def test_the_lesson_has_every_line_in_every_language():
    columns = tongues._columns()
    assert set(columns) == {"ru", "kk", "en", "tr"}
    assert all(line.strip() for column in columns.values() for line in column)


@pytest.mark.parametrize("line, thought", [
    ("Мысық балықты жеді.", (False, "съесть", {"subject": "кошка", "direct_object": "рыба"})),
    ("Kedi süt içiyor.", (False, "пить", {"subject": "кошка", "direct_object": "молоко"})),
    ("The cat does not drink water.", (True, "пить", {
        "subject": "кошка", "direct_object": "вода"})),
    # a form the lesson has not: what turns it is known from other doings
    ("Әкем терезені ашпайды.", (True, "открыть", {"subject": "папа", "direct_object": "окно"})),
    # a name stays a name, without the ending that shows its place
    ("Марат Қостанайда тұрады.", (False, "жить", {"subject": "марат", "location": "қостанай"})),
    # «I» is the one who speaks
    ("I love coffee.", (False, "любить", {"subject": "ты", "direct_object": "кофе"})),
    # what someone is
    ("Ali doktor.", (False, "быть", {"subject": "ali", "predicate_complement": "врач"})),
    # «не» is «what» here, not «not»
    ("Ит не ішеді?", (False, "пить", {"subject": "собака", "direct_object": "что"})),
])
def test_read_into_the_same_thought(line, thought):
    assert said(line) == thought


@pytest.mark.parametrize("line", [
    "Кошка съела рыбу.", "Купил iPhone вчера.", "лол кек чебурек", "Мой ник Meg@Tr0n",
    "Привет, ты где?", "Qwerty blorp zindle.",
])
def test_what_is_no_other_language_is_left_alone(line):
    assert not tongues.read(line)


def test_off_as_before(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TONGUES", "0")
    assert not any("tongue:kk" in t.evidence for t in read_thoughts("Мысық балықты жеді."))
