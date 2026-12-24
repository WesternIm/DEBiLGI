"""What stands in a found line in the form the question asks for it in."""

import pytest

from debilgi.language.asked_form import told


@pytest.mark.parametrize("question, line, answer", [
    ("Кто собирался в Кракове, чтобы послушать лекции Зимина?",
     "Ремесленники заполняли Краков, чтобы послушать лекции Зимина.", "Ремесленники"),
    ("Какое ущелье лежит между Осиновкой и Липками?",
     "Река идёт между Осиновкой и Липками, через Волчье ущелье, размытое весной.",
     "Волчье ущелье"),
    ("Из какого рода была жена Тимура?", "Тимур женился на Алие из рода найманов.",
     "из рода найманов"),
    ("К чему привела постройка дороги?",
     "Постройка дороги привела к росту посёлков и обмелению озёр.",
     "к росту посёлков и обмелению озёр"),
    ("Какой прибор сняли с орбиты?", "Прибор Lumen Star 3 сняли с орбиты.",
     "Прибор Lumen Star 3"),
])
def test_it_is_taken_as_it_stands(question, line, answer):
    assert told(question, line) == answer


@pytest.mark.parametrize("question, line", [
    # two things stand so
    ("Кто собирался в Кракове?", "Ремесленники и студенты приезжали в Краков, а купцы уезжали."),
    ("Какое ущелье лежит у реки?", "У реки лежат Волчье ущелье и Лисье ущелье."),
    # much is not there
    ("Чем не занимаются пекари?", "Пекари занимаются хлебом."),
    # nothing is told of what kind it is
    ("Какой прибор сломался?", "Этот прибор сломался."),
    ("Почему сломался прибор?", "Прибор сломался."),
])
def test_nothing_is_told_where_it_is_not_clear(question, line):
    assert told(question, line) is None
