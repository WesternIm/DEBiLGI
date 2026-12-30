"""How long it was, by two dates found in a text."""

import pytest

from debilgi.reckoning import how_long


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


@pytest.mark.parametrize("question, piece, answer", [
    ("Сколько лет он прожил?", "3 мая 1801, Тверь — 2 мая 1860", "58 лет"),
    ("Сколько лет он прожил?", "1801—1860", "примерно 59 лет"),
    ("Сколько дней шла осада?", "с 28 февраля по 1 марта 1904 года", "2 дня"),
    ("Сколько длилась осада?", "март 1702 — ноябрь 1704", "2 года 8 месяцев"),
    ("Сколько лет царь был у власти?", "1890—1850 годах до н. э.", "примерно 40 лет"),
    ("Сколько веков стоял город?", "1441 по 1783", "примерно 3 века"),
    ("Сколько было жителей?", "1441 по 1783", None),
    ("Сколько есть видов?", "300 до 500", None),
    ("Сколько лет ему было?", "150 или даже 180 лет", None),
    ("Когда он жил?", "1801—1860", None),
    ("Несколько лет он прожил?", "1801—1860", None),
])
def test_between(question, piece, answer):
    assert how_long.between(question, piece) == answer


def test_the_other_date_is_taken_from_the_line():
    line = "Иван Петров (3 мая 1801, Тверь, Россия — 2 мая 1860) — лекарь, служил с 1825 года."
    assert how_long.told_by("Сколько лет прожил Петров?", "3 мая 1801, Тверь", line) == "58 лет"
    assert how_long.told_by("Сколько лет прожил Петров?", "лекарь", line) is None
