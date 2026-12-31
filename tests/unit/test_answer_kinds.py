"""What kind of answer is waited for: found from questions of people, none given by hand."""

import pytest

from debilgi.language import answer_kinds as kinds
from debilgi.language import learnt_reader


def test_only_the_outline_is_seen():
    assert kinds.outline("в 1863 году") == "a 94 a"
    assert kinds.outline("Андрей Рублёв") == kinds.outline("Иван Петров") == "Aa Aa"
    assert kinds.outline("раз два три четыре пять") == "a a a a+"


@pytest.mark.parametrize(("question", "right", "wrong"), [
    ("В каком году построили мост?", "в 1863 году", "Андрей Рублёв"),
    ("В какой стране он родился?", "Франция", "в 1792 году"),
    ("Сколько процентов жителей уехало?", "12 %", "Франция"),
    ("Какая фамилия была у мастера?", "Рублёв", "в 1863 году")])
def test_what_is_waited_for_fits_better(question, right, wrong):
    asks = learnt_reader.book().asks
    word = kinds.head(question, asks)
    assert kinds.fits(word, right) > kinds.fits(word, wrong)


def test_with_no_book_nothing_is_said(monkeypatch):
    monkeypatch.setattr(kinds, "_book", dict)
    kinds.waited_for.cache_clear()
    try:
        assert kinds.fits("год", "в 1863 году") is None
    finally:
        kinds.waited_for.cache_clear()
