"""Whatever way it is put, he says to himself what he is to find."""

import pytest

from debilgi.language import own_task

TOLD = ("Длина тела: от 40 см. Вес: 37 кг. Пингвины живут в море.", "какой вес у пингвинов?")


@pytest.mark.parametrize("said", ["найди из этого вес", "о весе", "вес?"])
def test_one_ask_in_many_words(said):
    assert "какой вес у пингвинов?" in own_task.set_by("найди вес", TOLD)
    assert own_task.set_by(said, TOLD)


@pytest.mark.parametrize(("said", "task"), [
    ("а длина?", "какая длина у пингвинов?"), ("а у китов?", "какой вес у китов?")])
def test_what_is_left_out_is_taken_from_the_talk(said, task):
    assert own_task.set_by(said, TOLD)[0] == task


@pytest.mark.parametrize("said", [
    "привет", "да", "Вес: 40 кг", "я купил хлеб", "пингвин хороший", "Пингвины спят."])
def test_what_tells_or_greets_is_no_task(said):
    assert own_task.set_by(said, TOLD) == ()


@pytest.mark.parametrize("said", ["неправильно", "неверно", "нет", "не то", "это не так", "плохо"])
def test_what_was_shown_is_turned_down(said):
    assert own_task.turned_down(said, TOLD) == ("какой вес у пингвинов?", 1)
    assert own_task.turned_down(said, (*TOLD, "нет")) == ("какой вес у пингвинов?", 2)


@pytest.mark.parametrize("said", ["привет", "да", "неделя", "неплохо", "нет, пингвины", "верно"])
def test_what_turns_nothing_down(said):
    assert own_task.turned_down(said, TOLD) is None


def test_an_ask_is_nothing_told():
    assert own_task.told_only((*TOLD, "о весе", "нет", "Киты спят.")) == [*TOLD, "Киты спят."]
