"""Things that have a height: how much a box holds, whether a thing goes in, how high the top is."""

from dataclasses import replace

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import ends, stands
from debilgi.reckoning import boxes

TRUNK = "Сундук длиной 90 см, шириной 50 см, высотой 40 см."


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_the_way_to_the_cubes_is_found_by_piling():
    way = boxes.short_way_to("cubes")
    assert way({"long": 20, "wide": 30, "high": 7, "1": 1, "2": 2}) == 4200


def test_what_to_hold_against_what_is_seen_in_the_lesson():
    assert boxes.lesson().ways == ("turned",)


@pytest.mark.parametrize(("told", "asked", "answer"), [
    (["Бассейн длиной 10 м, шириной 5 м, высотой 2 м."], "Какой объём бассейна?",
     "Объём = 10 * 5 * 2 = 100."),
    (["Куб со стороной 5 см."], "Какой объём куба?", "Объём = 5 * 5 * 5 = 125."),
    (["Комната длиной 4 м, шириной 3 м."], "Какой объём комнаты?",
     "Я не знаю, какая у комнаты высота."),
    (["Аквариум длиной 50 см, шириной 20 см, высотой 30 см."],
     "Сколько литров воды влезет в аквариум?", "30 литров."),
    (["Ящик длиной 6 см, шириной 4 см, высотой 3 см."],
     "Сколько кубиков со стороной 2 см влезет в ящик?", "3 * 2 * 1 = 6."),
    ([TRUNK, "Чемодан длиной 45 см, шириной 60 см, высотой 25 см."], "Чемодан влезет в сундук?",
     "Чемодан влезет в сундук."),  # turned the other way round it does
    ([TRUNK, "Картина длиной 100 см, шириной 45 см, высотой 2 см."], "Картина влезет в сундук?",
     "Картина не влезет в сундук."),
    ([TRUNK, "Мяч диаметром 45 см."], "Мяч влезет в сундук?", "Мяч не влезет в сундук."),
    ([TRUNK, "Книга весом 2 кг."], "Книга влезет в сундук?", None),
    (["Ворота шириной 2 метра.", "Телега шириной 180 см."], "Телега пройдёт в ворота?",
     "Телега пройдёт в ворота."),
    (["Тумба высотой 60 см.", "На тумбе стоит лампа высотой 45 см."],
     "На какой высоте верх лампы?", "105 см."),
    (["Пень высотой 30 см.", "На пне стоит горшок высотой 20 см."],
     "Какая высота у них вместе?", "50 см."),
    (["Дерево высотой 3 метра.", "Столб высотой 280 см."], "Что ниже, дерево или столб?",
     "Столб ниже."),
])
def test_of_sizes(told, asked, answer):
    assert boxes.answered(asked, told) == answer


@pytest.mark.parametrize(("told", "asked", "answer"), [
    (["Тарелка стоит на полке.", "Мышь сидит под полкой."], "Кто выше, мышь или тарелка?",
     "Тарелка выше."),
    (["Ваза стоит на столе.", "Кот спит на шкафу."], "Что выше, ваза или шкаф?", None),
    (["Ящик стоит на полу.", "Коробка стоит на ящике.", "Кот спит на коробке."],
     "Кто выше всех?", "Кот выше всех."),  # whatever it does there
])
def test_which_is_higher(told, asked, answer):
    assert ends.answered(asked, told) == answer


def test_what_a_thing_stands_on_is_under_it_and_nothing_goes_on_from_that():
    found = _scene("Ваза на столе.", "Тарелка на столе.", "Мяч в вазе.")
    under = {(s.one, s.other) for s in found if s.way.word == "под"}
    assert ("стол", "ваза") in under
    assert ("тарелка", "ваза") not in under
    assert not [s for s in found if s.so and replace(s, so=False) in found]


def _scene(*lines):
    return ends._scene(lines, stands.lesson())[0]
