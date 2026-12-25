"""A plane of cells: sizes counted on drawings, formulas found by itself, steps and turns."""

import random

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.reckoning import grid


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("told, asked, answer", [
    ("Комната 4 метра в длину и 3 метра в ширину.", "Какая площадь комнаты?",
     "Площадь = 4 * 3 = 12."),
    ("Комната 4 метра в длину и 3 метра в ширину.", "Какой периметр комнаты?",
     "Периметр = 2 * (4 + 3) = 14."),
    ("Кухня 5 на 2 метра.", "Какая площадь кухни?", "Площадь = 5 * 2 = 10."),
    ("Двор квадратный. Сторона двора 6 метров.", "Какая площадь двора?", "Площадь = 6 * 6 = 36."),
    ("Площадь огорода 120 метров. Длина огорода 12 метров.", "Какая ширина огорода?",
     "Ширина = 10."),
    ("Периметр поля 100, ширина 20.", "Какая площадь поля?", "Площадь = 600."),
    # not told, or it can be so and otherwise
    ("Комната большая.", "Какая площадь комнаты?", None),
    ("Площадь зала 12.", "Какая длина зала?", None),
])
def test_how_big(told, asked, answer):
    assert grid.answered(asked, [told]) == answer


def test_the_formulas_are_found_and_hold_on_rooms_never_drawn():
    picked = random.Random(7)
    for count in ("cells", "borders"):
        assert grid.short_way_to(count) is not None
        for _ in range(30):
            short = picked.randint(1, 60)
            long = picked.randint(short, 90)
            assert grid.counted(count, long, short) == grid.COUNTS[count](
                grid.rectangle(long, short))


def test_no_lesson_no_answer(monkeypatch, tmp_path):
    monkeypatch.setenv(grid.ENV_LESSON, str(tmp_path / "none.txt"))
    assert grid.answered("Какая площадь кухни?", ["Кухня 5 на 2 метра."]) is None


@pytest.mark.parametrize("told, asked, answer", [
    ("Робот прошёл 3 шага на север. Потом робот прошёл 3 шага на юг.", "Робот там, где начал?",
     "Да, робот там же."),
    ("Робот прошёл 4 метра на восток и 3 метра на запад.", "На сколько метров робот от начала?",
     "1 метр."),
    ("Кот прошёл 3 шага на север и 5 шагов на восток.", "Где кот?",
     "Кот дальше начала: 5 шагов на восток и 3 шага на север."),
    ("Даша смотрит на север. Даша повернулась направо.", "Куда смотрит Даша?",
     "Даша смотрит на восток."),
    ("Даша смотрит на юг. Мяч лежит восточнее Даши.", "Мяч слева от Даши?", "Да, мяч слева."),
    ("Ваня пошёл на север.", "Где Ваня?", None),  # how far was not told
])
def test_where_one_comes(told, asked, answer):
    assert grid.answered(asked, [told]) == answer


def test_turns_and_steps_add_up_as_on_a_map():
    picked, ways = random.Random(3), {"север": (0, 1), "восток": (1, 0), "юг": (0, -1),
                                      "запад": (-1, 0)}
    around = list(ways)
    for _ in range(40):
        facing, at = picked.randrange(4), [0, 0]
        lines = [f"Глеб смотрит на {around[facing]}."]
        for _ in range(4):
            turn, word = picked.choice([(1, "направо"), (-1, "налево"), (2, "назад")])
            facing = (facing + turn) % 4
            lines.append(f"Глеб повернулся {word}.")
            steps = picked.randint(1, 9)
            lines.append(f"Глеб прошёл {steps} метров вперёд.")
            for i in (0, 1):
                at[i] += steps * ways[around[facing]][i]
        assert grid.answered("Куда смотрит Глеб?", lines) == f"Глеб смотрит на {around[facing]}."
        goer = grid._walked(lines, grid.lesson())["глеб"]
        assert goer.at == tuple(at)


def test_one_who_only_stands_somewhere_looks_nowhere():
    told = ["Оля смотрит на юг.", "Фонарь стоит западнее Оли."]
    assert grid.answered("Фонарь справа от Оли?", told) == "Да, фонарь справа."
    assert grid.answered("Куда смотрит фонарь?", told) is None


def test_turned_from_the_way_it_went():
    told = ["Робот прошёл 5 шагов на север.", "Робот повернул направо.",
            "Робот прошёл 2 шага вперёд."]
    assert "2 шага на восток" in grid.answered("Где робот?", told)
    assert grid.answered("Куда смотрит робот?", told[:1]) is None


@pytest.mark.parametrize(("told", "asked", "answer"), [
    (["Вера смотрит на север.", "Вера повернулась кругом."], "Куда смотрит Вера?", "на юг"),
    (["Тимур прошёл 2 км на запад.", "Тимур повернул направо.", "Тимур прошёл 3 км."],
     "Где Тимур?", "2 км на запад и 3 км на север"),
    (["Катер проплыл 6 км на восток.", "Катер развернулся.", "Катер проплыл 2 км."],
     "На каком расстоянии катер от начала?", "4 км"),
    (["Лена прошла 2 км на запад.", "Лена прошла 500 метров на восток."],
     "На каком расстоянии Лена от начала?", "1500 метров"),
    (["Вера смотрит на север.", "Картина висит западнее Веры.", "Лампа висит восточнее Веры."],
     "Что слева от Веры?", "Слева картина."),
    (["Вера смотрит на север.", "Вера повернулась."], "Куда смотрит Вера?", None),
    (["Тимур прошёл 2 км на запад.", "Тимур съел 3 яблока."], "Где Тимур?", "2 км на запад."),
    (["Тимур прошёл 5 км на север.", "Потом Тимур прошёл ещё 3 км."], "Где Тимур?",
     "8 км на север."),
    (["Тимур прошёл 5 км на север.", "Тимур прошёл 3 км к реке."], "Где Тимур?", None),
    (["Тимур прошёл 5 км на север.", "Тимур прошёл 3 км обратно."], "Где Тимур?", None),
    (["Тимур прошёл 5 км на север.", "Тимур не прошёл 3 км на юг."], "Где Тимур?",
     "5 км на север."),
    (["Тимур прошёл 5 км на север.", "Тимур увидел реку шириной 3 км."], "Где Тимур?",
     "5 км на север."),
    (["Тимур прошёл 5 км на север, потом повернул налево и прошёл 2 км."], "Где Тимур?",
     "2 км на запад и 5 км на север."),
    (["Магазин в 3 км на север от дома."], "Где магазин?", None),
])
def test_ways_and_sides(told, asked, answer):
    said = grid.answered(asked, told)
    assert said is None if answer is None else said.endswith(answer) or answer in said
