"""Joint reasoning and the boundaries where an isolated number is not an answer."""

from fractions import Fraction

import pytest

from debilgi import config
from debilgi.language import thinking
from debilgi.reckoning import on_table, providers
from debilgi.reckoning.quantities import Quantity, Rule, Table


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_search_is_goal_directed_and_keeps_grounds():
    table = Table()
    a, b, c, d = (Quantity(k, "x", "") for k in "abcd")
    table.tell(a, Fraction(5), "reading")
    table.offer(Rule((c,), b, "cycle", lambda n: n))
    table.offer(Rule((b,), c, "copy", lambda n: n))
    table.offer(Rule((a,), d, "unrelated", lambda n: pytest.fail("unrelated rule")))
    assert table.solve(c).answer is None
    table.offer(Rule((a,), b, "given", lambda n: n))
    got = table.solve(c)
    assert got.answer.value == 5 and got.answer.grounds == (b,)
    assert got.facts[b].grounds == (a,)
    table.tell(b, Fraction(6), "disagreement")
    assert table.solve(c).conflict and table.solve(c).answer is None


def test_no_depth_setting_and_turn_can_stop():
    table = Table()
    start = Quantity("stock", "q", "")
    table.tell(start, Fraction(1), "start")
    last = start
    for i in range(1, 1501):
        after = Quantity("stock", "q", "", i)
        table.offer(Rule((last,), after, "same", lambda n: n))
        last = after
    assert table.solve(last).answer.value == 1
    with thinking.of_a_turn(-1) as turn:
        assert not table.solve(last).answer and turn.stopped


def test_provider_composition_without_language_or_matching_by_value():
    table = Table()
    table.tell(Quantity("borders", "x", "см"), Fraction(30), "first")
    table.tell(Quantity("square", "x", ""), Fraction(1), "shape")
    table.tell(Quantity("high", "y", "м"), Fraction(5), "other")
    goal = Quantity("cubes", "x", "мм³")
    table.provide(providers.solid)
    table.provide(providers.plane)
    table.provide(providers.conversions(table))
    assert not table.solve(goal).answer
    table.tell(Quantity("high", "x", "см"), Fraction(1, 5), "height")
    found = table.solve(goal)
    assert found.answer.value == 11250
    assert {f.source for f in found.facts.values()} == {
        "first",
        "shape",
        "height",
        "grid",
        "measures",
        "boxes",
    }


@pytest.mark.parametrize(
    ("story", "expected"),
    [
        (
            "Основание коробки квадратное. Периметр основания 20 см. Высота 10 см. Какой объём?",
            "250 см³",
        ),
        (
            "Основание шмяка квадратное. Периметр основания 24 см. Цена 99 рублей. "
            "Высота 2 дм. Какой объём шмяка?",
            "720 см³",
        ),
        ("Основание коробки квадратное. Периметр основания 20 см. Какой объём?", "высота"),
        ("Периметр основания 20 см. Высота 10 см. Какой объём?", "не знаю"),
        (
            "Основание шкафа квадратное. Периметр основания 12 см. Высота 9 кг. Какой объём?",
            "не знаю",
        ),
        (
            "Основание коробки квадратное. Периметр основания 12 см. "
            "Высота ящика 6 см. Какой объём коробки?",
            "высота",
        ),
        (
            "Основание коробки квадратное. Периметр основания 12 см. "
            "Высота 6 см. Высота 5 см. Какой объём?",
            "не знаю",
        ),
        ("Было 40 монет. Половину отдал Оле. Потом потерял 5. Сколько осталось?", "= 15."),
        (
            "Было 80 зорков. Четверть отдал. Цена 9 рублей. Потерял 6. "
            "Половину отдал. Сколько осталось?",
            "= 27.",
        ),
        ("Было 80 зорков. Потерял 6. Четверть отдал. Сколько осталось?", "= 55,5."),
        ("Было 36 шмяков. Отдал 25%. Потом потерял 5. Сколько осталось?", "= 22."),
        ("Было 12 монет. Половину отдал. Потерял 9. Сколько осталось?", "не знаю"),
        ("Скорость 60 км/ч. Ехал с 8:00 до 9:30. Какой путь?", "90 км"),
        ("Скорость 15 км/ч. Шёл с 8:20 до 8:50. Какое расстояние?", "7,5 км"),
        ("Скорость 15 км/ч. Шёл с 23:00 до 2:30. Какое расстояние?", "не знаю"),
    ],
)
def test_combinations(story, expected):
    assert expected in on_table.answered(story)


@pytest.mark.parametrize(("length", "expected"), [("23", "Да."), ("19", "Нет.")])
def test_fit_with_a_derived_side(length, expected):
    facts = [
        "Основание шмяка квадратное.",
        "Периметр основания 24 см.",
        "Высота 2 дм.",
        f"Ящик длиной {length} см, шириной 9 см, высотой 8 см.",
    ]
    assert on_table.answered("Шмяк влезет в ящик?", facts) == expected


def test_does_not_take_over_unrelated_or_disabled_skills(monkeypatch):
    assert on_table.answered("Сколько будет 2 + 8?") is None
    assert on_table.answered("Было 40 монет. Половину отдал. Сколько осталось книг?") is None
    monkeypatch.setenv("DEBILGI_THOUGHT_SHARES", "0")
    assert on_table.answered("Было 60 монет. Половину отдал. Сколько осталось?") is None


@pytest.mark.parametrize(
    ("story", "answer"),
    [
        ("Скорость поезда 60 км/ч. Автобус ехал с 8:00 до 9:30. Какой путь?", "не знаю"),
        ("Скорость поезда 60 км/ч. Поезд ехал с 8:00 до 9:30. Какой путь поезда?", "= 90 км."),
        ("Скорость 12 км/ч. Ехал с 8:00 до 8:20. Какой путь в метрах?", "= 4000 м."),
        ("Было 40 монет. Половину отдал Оле. Петя потерял 3. Сколько осталось?", "не знаю"),
        ("Было 40 монет. 1/4 отдал Оле. Потерял 5. Сколько осталось?", "= 25."),
        ("Скорость 30 км/ч. Какой путь?", "время движения"),
        ("Ехал с 8:00 до 9:00. Какой путь?", "скорость"),
        ("Половину отдал Оле. Потом потерял 5. Сколько осталось?", "начальное количество"),
    ],
)
def test_owner_unit_and_missing_inputs(story, answer):
    assert answer in on_table.answered(story)


def test_operations_require_consistent_evidence(tmp_path, monkeypatch):
    path = tmp_path / "lesson.txt"
    monkeypatch.setattr(on_table, "_LESSON", path)
    try:
        for output, expected in [(15, 21), (8, 10), (17, None)]:
            # The same label may stand for different operations in different lessons.
            path.write_text(f"test|5|3|{output}\n", encoding="utf-8")
            on_table.lesson.cache_clear()
            op = on_table.lesson().operations.get("test")
            assert (op(Fraction(7), Fraction(3)) if op else None) == expected
    finally:
        on_table.lesson.cache_clear()


@pytest.mark.parametrize(
    ("text", "result"),
    [
        ("Путь 84 км. Скорость 56 км/ч. Какое время движения?", "= 1,5 ч."),
        ("Ехал 3 часа. Путь 54 км. Какая скорость?", "= 18 км/ч."),
        ("Скорость 24 км/ч. 45 минут. Какой путь?", "= 18 км."),
        ("Дно сосуда квадратное. Объём 144 см³. Высота 4 см. Какой периметр?", "= 24 см."),
        ("У Васи было 36 монет, он отдал половину, а потом потерял 7. Сколько осталось?", "= 11."),
        ("Скорость 55 км/ч. Отдыхал с 8:10 до 9:10. Какой путь?", "не знаю"),
        ("Скорость 55 км/ч. Дремал 2 часа. Какой путь?", "не знаю"),
        ("Предельная скорость 80 км/ч. Ехал 3 часа. Какой путь?", "не знаю"),
        ("Было 24 монеты. Надеялся отдать половину. Потерял 4. Сколько осталось?", "не знаю"),
        (
            "Было 24 монеты. Отдал половину. Вернули треть отданного. Потерял 4. Сколько осталось?",
            "не знаю",
        ),
        ("Скорость 70 км/ч. Ехал 2 часа. Какой путь не проехал?", "не знаю"),
        ("Скорость 0 км/ч. Путь 0 км. Сколько времени?", "не знаю"),
    ],
)
def test_reversals_and_unexplained_context(text, result):
    assert result in on_table.answered(text)


def test_fresh_relation_from_lesson_only(monkeypatch, tmp_path):
    path = tmp_path / "examples.txt"
    path.write_text(
        """type|a||numbers||шаг
type|b||numbers||размах
type|c||numbers||граница
connector|[Какая] величина?
a|[Шаг] 2.
b|[Размах] 7.
c|[Граница] 9.
link|c|a|b||example
c|2|7|9
c|5|3|8
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(on_table, "_LESSON", path)
    on_table.lesson.cache_clear()
    try:
        assert "= 17." in on_table.answered("Шаг 6. Размах 11. Какая граница?")
        assert "= 6." in on_table.answered("Граница 17. Размах 11. Какой шаг?")
        assert "= 11." in on_table.answered("Шаг 6. Граница 17. Какой размах?")
    finally:
        on_table.lesson.cache_clear()


def test_every_lesson_relation_can_recover_each_column():
    known = on_table.lesson()
    for link in [*known.relations, *known.changes.values(), known.portion]:
        inputs = tuple(map(Fraction, (11, 3)[: len(link.kinds) - 1]))
        values = (*inputs, link.directions[-1](*inputs))
        keys = tuple(Quantity(k, "x", "") for k in link.kinds)
        for i, goal in enumerate(keys):
            table = Table()
            for j, key in enumerate(keys):
                if i != j:
                    table.tell(key, values[j], "given")
            for rule in link.rules(keys):
                table.offer(rule)
            result = table.solve(goal)
            assert result.answer is not None, (link.kinds, i)
            assert result.answer.value == values[i]


def test_single_skill_keeps_working_in_the_given_unit():
    answer = on_table.answered("Какая площадь двора?", ["Двор квадратный. Сторона двора 7 метров."])
    assert answer == "Площадь = 7 * 7 = 49."
    assert "490000 см²" in on_table.answered(
        "Какая площадь двора в см²?", ["Двор квадратный. Сторона двора 7 метров."]
    )
