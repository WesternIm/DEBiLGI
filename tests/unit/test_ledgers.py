"""Which word closes a list is found from the lists, whatever language they are in."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from debilgi.reckoning.ledgers import Entry, answered, find, read_list, tried, why

BILLS = ["Хлеб 30, сыр 40, куро 70", "Чай 15, мёд 20, соль 5, куро 40", "Мыло 12, нитки 7, куро 19"]


def _lists(seed: int, many: int, close):
    """Lists in words nobody knows; ``close``: what stands by the last word, or ``None``."""
    rng = random.Random(seed)
    words = ["ta", "ri", "mo", "keu", "sla", "ondo", "pim", "vur"]
    for _ in range(many):
        numbers = [Fraction(rng.randint(1, 90)) for _ in range(rng.randint(2, 6))]
        told = tuple(Entry((rng.choice(words),), n) for n in numbers)
        yield (*told, Entry(("zeb",), close(numbers))) if close else told


def test_a_list_is_read():
    told = [(e.words, e.number, e.sure) for e in read_list("Хлеб 30 ½, *301 7, лук …, соль 3,5")]
    assert [t for t in told if t[2]] == [
        (("хлеб",), Fraction(61, 2), True), (("*301",), Fraction(7), True),
        (("соль",), Fraction(7, 2), True)]
    assert [t[0] for t in told if not t[2]] == [("лук",)]
    assert [e.number for e in read_list("KU-RO 130 ½")] == [Fraction(261, 2)]
    assert not read_list("A 5, B …7")[1].sure and not read_list("A 5 …")[0].sure


@pytest.mark.parametrize("way, close", [
    ("sum", sum), ("count", lambda n: Fraction(len(n))), ("largest", max),
    ("left", lambda n: n[0] - sum(n[1:]))])
def test_the_way_is_found_too(way, close):
    found = find(_lists(1, 8, close))
    assert [(f.word, f.way) for f in found] == [("zeb", way)] and found[0].right >= 6


def test_it_is_asked_of_lists_it_was_not_found_on():
    assert find(_lists(2, 8, sum))[0].word == "zeb"
    other = tried(_lists(3, 8, sum), "zeb", "sum")
    assert other.right == len(other.cases) == 8 and other.by_chance < 1e-6


def test_nothing_is_found_where_nothing_is():
    assert not any(find(_lists(seed, 12, None)) for seed in range(12))
    rng = random.Random(5)
    assert not any(find(_lists(seed, 12, lambda n: Fraction(rng.randint(1, 300))))
                   for seed in range(12))


def test_the_lost_is_counted_apart():
    lists = [read_list(line) for line in (*BILLS, "Рис 5, лук …, куро 40", "Рис 5, лук 8, куро ?")]
    found = find(lists)[0]
    assert (found.word, found.right, len(found.cases), found.lost) == ("куро", 3, 3, 1)


@pytest.mark.parametrize("asked, said", [
    ("Рис 25, перец 6, куро?", "Наверное, 25 + 6 = 31."),
    ("Рис 2,5, перец 6, куро = ?", "Наверное, 2,5 + 6 = 8,5."),
    ("Что значит «куро»?",
     "Наверное, у слова «куро» стоит сумма чисел перед ним: 12 + 7 = 19. Сошлось 3 из 3."),
    ("Что такое хлеб?", None), ("Рис 25, перец 6, мыло?", None), ("куро", None),
    ("Рис …, перец 6, куро?", None)])
def test_in_talk(asked, said):
    assert answered(asked, BILLS) == said


def test_one_list_shows_nothing():
    assert answered("Что такое куро?", BILLS[:1]) is None


def test_why():
    assert why([*BILLS, "Рис 25, перец 6, куро?"]) == (
        "У слова «куро» стоит сумма чисел перед ним: 12 + 7 = 19. Сошлось 3 из 3.")
    assert why([*BILLS, "Как дела?"]) is None
