"""A name whose forms are not known is said as it was heard, one and not many."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.concept_web import _PART
from debilgi.language.marks import Clause, scene
from debilgi.language.productive_nlg import ConceptLexeme, _strange_name, realize_thought


def _said(doing: str, *said: tuple[str, str]) -> str:
    thought = scene(Clause(doing, said, False, "past"), lambda word, role: ConceptLexeme(
        word, word, _PART.get(role, "noun")), {})
    return realize_thought(thought)[0].text


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("words, text", [
    ((("бумын", "who"), ("отюкен", "at")), "Бумын сидел в отюкене."),
    ((("бильге", "who"), ("отюкен", "at")), "Бильге сидел в отюкене."),
    ((("ковальски", "who"), ("город", "at")), "Ковальски сидел в городе."),
])
def test_one_stays_one(words, text) -> None:
    assert _said("сидеть", *words) == text


def test_what_one_goes_into_is_a_place() -> None:
    assert _said("прийти", ("каган", "who"), ("отюкен", "to")) == "Каган пришёл в отюкен."
    assert _said("прийти", ("каган", "who"), ("город", "to")) == "Каган пришёл в город."


def test_known_words_are_no_strange_names() -> None:
    assert not [w for w in ("дети", "люди", "часы", "ножницы", "волосы", "каган", "марина",
                            "петров", "отюкен") if _strange_name(w)]


@pytest.mark.parametrize("line, doer", [
    ("Бильге живёт в Омске.", "бильге"), ("Бумын живёт в Омске.", "бумын"),
    ("Где живёт Бумын?", "бумын"), ("Вчера звонил Бильге.", "я"),
    # a slip in a known word is no name
    ("Сабаке купил корм.", None), ("Сабаке нужен корм.", "корм"),
    ("Бильге нравится Омск.", "омск"),
])
def test_a_name_left_alone_with_the_doing_is_the_doer(line, doer) -> None:
    from debilgi.language.semantic_graph import read_thoughts

    assert [d.argument.head.lemma for t in read_thoughts(line, perspective="other")
            for d in t.dependencies if d.role == "subject"] == ([doer] if doer else [])


@pytest.mark.parametrize("line, who, what", [
    ("Акела волк.", "акела", "волк"), ("Балу медведь.", "балу", "медведь"),
    ("Шерхан тигр.", "шерхан", "тигр"), ("Каа змея.", "каа", "змея"),
    ("Акела серый?", "акела", "серый"), ("Кто Акела?", "акела", "кто"),
    ("Петра брат.", None, None), ("Делу время.", None, None),
])
def test_who_someone_is_names_them(monkeypatch, line, who, what) -> None:
    """A word that only a dictionary holds («Акел», the town of «Шерхан») is no word people say."""
    from debilgi.language import heard_forms
    from debilgi.language.heard_forms import HeardForms
    from debilgi.language.semantic_graph import read_thoughts

    book = HeardForms(said={"петр": 45, "дело": 90, "бал": 4, "волк": 30})
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    told = read_thoughts(line, perspective="user")
    assert [{d.role: d.argument.head.lemma for d in t.dependencies} for t in told] == (
        [{"subject": who, "predicate_complement": what}] if who else [])
