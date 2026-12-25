"""How things stand to one another, and what follows, learned from small told scenes."""

import random

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import stands
from debilgi.language.semantic_graph import moves_on_records, read_thoughts
from debilgi.language.stands import Stand, Way


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def asked(story, question):
    facts = tuple(t for line in story.split(". ") for t in read_thoughts(
        line.rstrip(".") + ".", perspective="other"))
    (q,) = read_thoughts(question)
    kind, thought = moves_on_records(q, facts, single=frozenset())[0]
    return kind if kind in {"unknown", "cannot_be"} or "correction" in thought.evidence else (
        not thought.negated)


@pytest.mark.parametrize("story, question, answer", [
    ("Кольцо в шкатулке. Шкатулка в комоде. Комод в спальне.", "Кольцо в спальне?", True),
    ("Кольцо в шкатулке. Шкатулка в комоде.", "Комод в шкатулке?", False),
    ("Стул левее стола. Стол левее шкафа.", "Шкаф правее стула?", True),
    ("Стул левее стола. Лампа левее стола.", "Стул левее лампы?", "unknown"),
    ("Школа севернее парка. Парк севернее рынка.", "Рынок южнее школы?", True),
    ("Чашка стоит на столе. Под столом лежит ковёр.", "Чашка выше ковра?", True),
    # the same with words nobody has heard
    ("Зюка в бряке. Бряк в шмарнике.", "Зюка в шмарнике?", True),
    # where a thing goes, what is in it goes too
    ("Ключ в сумке. Аня унесла сумку на кухню.", "Ключ на кухне?", True),
    ("Марка в альбоме. Альбом лежит на полке. Глеб переложил альбом в ящик.",
     "Марка на полке?", False),
    ("Щенок в корзине. Корзина в машине. Корзину вынесли из машины.", "Щенок в машине?", False),
    # what was told can't be together
    ("Ящик в мешке. Мешок в ящике.", "Где ящик?", "cannot_be"),
])
def test_what_follows(story, question, answer):
    assert asked(story, question) == answer


def test_nothing_that_does_not_follow():
    """Things put in a row by chance, a part of it told: just what the told part settles."""
    known = stands.lesson()
    left, right = (Way("быть", "comparison", w) for w in ("левый", "правый"))
    for seed in range(40):
        draw = random.Random(seed)
        row = draw.sample("абвгдежз", 6)
        told = {Stand(left, *pair) if draw.random() < 0.5 else Stand(right, *pair[::-1])
                for pair in (sorted(draw.sample(row, 2), key=row.index) for _ in range(5))}
        before = {(s.one, s.other) if s.way == left else (s.other, s.one) for s in told}
        while more := {(a, d) for a, b in before for c, d in before if b == c} - before:
            before |= more
        found = known.follows(told)
        assert {(s.one, s.other) for s in found if s.way == left and s.so} == before
        assert {(s.other, s.one) for s in found if s.way == left and not s.so} <= before


def test_off_each_line_answers_by_itself(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_SCENE", "0")
    assert asked("Кольцо в шкатулке. Шкатулка в комоде.", "Кольцо в комоде?") == "unknown" or (
        asked("Кольцо в шкатулке. Шкатулка в комоде.", "Кольцо в комоде?") is not True)
