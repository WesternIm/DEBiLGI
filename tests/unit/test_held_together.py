"""Every word of a line goes with some word of it, and the line is held together at once."""

import pytest

from debilgi.language.by_places import seen
from debilgi.language.held_together import SURE, TOP, held, ties, weights


def _goes(text):
    line = seen(text)
    return {line.low[t.word]: "" if t.goes_with == TOP else line.low[t.goes_with]
            for t in ties(line)}


@pytest.mark.parametrize("text, some", [
    ("Соседи вчера подарили бабушке рыжего кота.",
     {"соседи": "подарили", "бабушке": "подарили", "рыжего": "кота"}),
    ("Рыжего кота бабушке подарили соседи.", {"соседи": "подарили", "кота": "подарили"}),
    ("Программа читает файл с диска.", {"программа": "читает", "файл": "читает", "с": "диска"}),
    ("Книга лежит на столе в большой комнате.",
     {"книга": "лежит", "столе": "лежит", "большой": "комнате"}),
])
def test_words_find_the_word_they_go_with(text, some):
    found = _goes(text)
    assert {k: found[k] for k in some} == some


@pytest.mark.parametrize("text", [
    "Природа этого явления не может быть понята в рамках классических представлений.",
    "ну типо шейдеры накинь и норм, а то графика из пеинта",
    "Перспективы развития сферы высоких технологий.",
])
def test_no_word_is_passed_over(text):
    line = seen(text)
    found = ties(line)
    assert [t.word for t in found] == [i for i, one in enumerate(line.looks) if one.part != "mark"]
    assert sum(t.goes_with == TOP for t in found) >= 1
    for a in found:  # no tie crosses another
        for b in found:
            if a.goes_with >= 0 and b.goes_with >= 0:
                (x, y), (p, q) = sorted((a.word, a.goes_with)), sorted((b.word, b.goes_with))
                assert not x < p < y < q


def test_a_guess_is_known_for_a_guess():
    found = ties(seen("Мать любит дочь, а ту хмырь бормотуха квазиморфно."))
    assert any(t.ahead < SURE for t in found) and any(t.ahead >= SURE for t in found)


def test_the_best_tie_gives_way_where_all_together_pull_more():
    assert held({0: {TOP: 5.0, 1: 4.0}, 1: {TOP: 5.0, 0: 1.0}}) == {0: 1, 1: TOP}


def test_every_weight_can_be_read():
    assert all(isinstance(k, str) and isinstance(v, float) for k, v in weights().items())
