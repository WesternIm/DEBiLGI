"""How long to think is written down nowhere: a line of thought goes on while something new comes."""

import pytest

from debilgi.language import thinking
from tests.integration.test_asking_talk import _talk, all_on  # noqa: F401

SAID = ("идёт дождь", "дорога мокнет", "машина скользит", "водитель кричит", "собака лает",
        "кот прячется", "бабушка просыпается", "чайник кипит", "окно потеет", "мальчик рисует",
        "мама улыбается", "папа поёт", "сосед стучит", "дверь скрипит", "лампа гаснет")
RULES = [f"Если {a}, то {b}." for a, b in zip(SAID, SAID[1:], strict=False)]


@pytest.mark.parametrize("said, has", [
    ([*RULES, "Идёт дождь.", "Лампа гаснет?"], "Лампа гаснет."),
    ([*RULES[::-1], "Идёт дождь.", "Лампа гаснет?"], "Лампа гаснет."),
    (["Все зорки милты.", "Все милты бурны.", "Все бурны зорки.", "Глеб зорк.", "Глеб бурн?"],
     "Глеб бурн."),
    (["Все бурны финты.", "Все финты тарпы.", "Все тарпы бурны.", "Рома финт.", "Рома лает?"],
     "не знаю"),
])
async def test_a_thought_goes_as_far_as_it_leads(tmp_path, said, has):
    assert has in await _talk(tmp_path, said)


async def test_not_thought_through_is_not_not_knowing(tmp_path, monkeypatch):
    monkeypatch.setenv(thinking.ENV_SECONDS, "0")
    assert "Не успел додумать" in await _talk(
        tmp_path, ["Все врачи повара.", "Все повара любят мёд.", "Глеб врач.", "Глеб любит рыбу?"])


def test_a_turn_inside_a_turn_is_part_of_it():
    with thinking.of_a_turn(0) as turn, thinking.of_a_turn() as same:
        assert same is turn
        assert not thinking.goes_on()
        assert thinking.was_stopped()
    assert thinking.goes_on()
