"""A word no dictionary has is a word of its own, and a slip only for a word people use."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import extract_meanings


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    """All of thinking on, with a book that heard a few words said."""
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    book = HeardForms(common=frozenset({"картошку", "учитель", "позвонил", "расписание"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    DEFAULT_MORPHOLOGY.analyze_sentence.cache_clear()
    yield
    DEFAULT_MORPHOLOGY.analyze_sentence.cache_clear()


def _kept(line: str) -> list[str]:
    return [realize_thought(t)[0].text for r in extract_meanings(line, "e") for t in r.conclusions]


@pytest.mark.parametrize("word, lemma", [
    ("воркер", "воркер"), ("логгер", "логгер"), ("кибальчиш", "кибальчиш"), ("шейдер", "шейдер"),
    ("кортошку", "картошка"), ("учитиль", "учитель"), ("пазвонил", "позвонить"),
])
def test_a_slip_is_only_for_a_word_people_use(word, lemma) -> None:
    readings = DEFAULT_MORPHOLOGY.parse_word(word)
    assert lemma in {r.lemma for r in readings}
    assert all((r.corrected_form is None) == word.startswith(lemma) for r in readings)


@pytest.mark.parametrize("line", [
    "Воркер отправил отчёт.", "Логгер открыл файл.", "Кибальчиш открыл окно.",
    "Глокая куздра открыла дверь.", "Тестовый сервис пишет логи.", "Мама видела воркера.",
    "Мемная картинка понравилась маме.",
])
def test_a_new_word_is_kept_as_it_was_told(line) -> None:
    assert _kept(line) == [line]


@pytest.mark.parametrize("line, meant", [
    ("Мама купила кортошку.", "Мама купила картошку."),
    ("Учитиль открыл окно.", "Учитель открыл окно."),
])
def test_a_line_with_a_slip_is_read(line, meant) -> None:
    assert _kept(line) == [meant]


def test_with_no_book_a_surname_is_no_slip_even_so(monkeypatch) -> None:
    monkeypatch.setattr(heard_forms, "heard", lambda: None)
    assert DEFAULT_MORPHOLOGY.parse_word("воркер")[0].lemma == "воркер"
    assert DEFAULT_MORPHOLOGY.parse_word("кортошку")[0].lemma == "картошка"


def test_nothing_changes_while_it_is_off(monkeypatch) -> None:
    monkeypatch.setenv("DEBILGI_THOUGHT_HEARD", "0")
    assert DEFAULT_MORPHOLOGY.parse_word("воркер")[0].lemma == "волкер"
