"""A task told in words is reckoned from its numbers, and what stands in a text is not."""

import pytest

from debilgi.language import thought_board
from debilgi.reckoning import by_steps

TEXT = ("Мост через реку построили в 1931 году. Его длина 420 метров, а ширина 18 метров. "
        "В 1975 году мост закрывали на ремонт.")
TASK = "У Оли было 18 марок. Она подарила брату 7 марок. Сколько марок осталось у Оли?"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for name in ("LANGUAGE", "PARTS", "RULES", "INFERENCE", "LOOSE", "BOARD", "STEPS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def test_a_number_is_held_with_its_thing_and_its_doing():
    one, two = by_steps.numbers(by_steps.sentences(TASK), {})
    assert (one.value, one.thing) == (18, "марка") and (two.value, two.thing) == (7, "марка")
    assert two.doing == "подарить"


def test_which_words_are_numbers_was_learnt():
    words = by_steps.book().words
    assert words["вдвое"] == 2 and words["треть"] == 3 and words["минута"] == 60


def test_a_share_a_percent_and_thousands_are_one_number_each():
    lines = by_steps.sentences("Из 3 500 000 рублей ушло 20%, потом ещё 3/4 остатка.")
    assert [round(one.value, 3) for one in by_steps.numbers(lines, {})] == [3500000, 0.2, 0.75]


def test_what_is_to_be_reckoned_is_told_from_what_is_to_be_read():
    assert by_steps.is_task(TASK, ())
    assert not by_steps.is_task("Когда рабочие построили мост?", (TEXT,))
    assert not by_steps.is_task("Какова длина моста?", (TEXT,))


def test_the_way_is_shown_and_comes_to_what_is_said():
    found = by_steps.answered(TASK, ())
    first, doing, second, last = found.steps[-1]
    assert by_steps.reckon(doing, first, second) == pytest.approx(last)
    assert last == found.value
    assert 0 < found.trust < 1


def test_the_board_gives_no_line_of_a_task_for_its_answer(monkeypatch):
    found = thought_board.look(TASK, ())
    assert found.by_itself and "Ты написал" not in found.said()
    monkeypatch.setenv("DEBILGI_THOUGHT_STEPS", "0")
    old = thought_board.look(TASK, ())
    assert old is None or not old.by_itself
