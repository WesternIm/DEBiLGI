"""A quantity reaches the chat only after all its grounds have been found."""

import pytest

from tests.integration.test_asking_talk import _talk, all_on  # noqa: F401


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            ["Основание ящика квадратное. Периметр основания 28 см. Высота 3 см. Какой объём?"],
            "147 см³",
        ),
        (["Было 60 зорков.", "Треть отдал.", "Потерял 7.", "Сколько осталось?"], "= 33."),
        (["Основание коробки квадратное. Периметр основания 32 см. Какой объём?"], "высота"),
        (["Скорость 8 км/ч. Ехал с 10:00 до 10:45. Какой путь?"], "6 км"),
    ],
)
@pytest.mark.usefixtures("all_on")
async def test_answers_only_the_quantity_asked_for(tmp_path, lines, expected):
    assert expected in await _talk(tmp_path, lines)
