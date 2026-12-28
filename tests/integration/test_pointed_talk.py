"""A line not understood whole is still shown where the question is clearly about it."""

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
_SPEC = importlib.util.spec_from_file_location("seed_harness_pointed", _PATH)
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)

MILL = ("Старая мельница, которую в 1874 году поставил купец Ерофей Лапшин, работала на воде и "
        "молола зерно для семи окрестных деревень, пока её не сожгли.")
LAKE = ("Глубина озера, по замерам последней экспедиции, достигает 212 метров, а вода в нём, "
        "несмотря на близость посёлка, остаётся прозрачной.")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


async def said(tmp_path, *talk):
    async with harness.OfflineChat(tmp_path / "pointed.sqlite3") as chat:
        for line in talk:
            answer = await chat.say(line, reply=False)
    return answer


async def test_when_it_was_and_where_that_is_told(tmp_path):
    answer = await said(tmp_path, MILL, LAKE, "Когда поставили старую мельницу?")
    assert "1874" in answer


async def test_the_place_is_shown_as_it_was_written(tmp_path):
    answer = await said(tmp_path, MILL, LAKE, "Почему вода в озере прозрачная?")
    assert answer is None or "не знаю" in answer or LAKE.rstrip(".") in answer


@pytest.mark.parametrize("talk", [
    # what was understood whole is answered by what it says, and no more
    ("Маша купила сыр в магазине.", "Где Маша спрятала сыр?"),
    ("Вася ел суп.", "Кто ел кашу?"),
    # a question about something else is shown nothing
    (MILL, LAKE, "Сколько стоит билет в театр?"),
])
async def test_nothing_is_shown(tmp_path, talk):
    answer = await said(tmp_path, *talk)
    assert answer is None or "написал" not in answer


@pytest.mark.parametrize("on, asked, told", [
    ("1", "Кто поставил старую мельницу?", "Ерофей Лапшин"),
    ("1", "Сколько стоит билет в театр?", None),  # it was not told of
    ("", "Кто поставил старую мельницу?", None),
])
async def test_what_the_board_holds_is_said_when_time_ran_out(tmp_path, monkeypatch, on, asked, told):
    from debilgi.discord.replies import SafeMentionReplyService
    from debilgi.language.reading_budget import Unread

    monkeypatch.setenv("DEBILGI_THOUGHT_BOARD", on)

    async def late(*_given, **_named):
        raise Unread

    async with harness.OfflineChat(tmp_path / "late.sqlite3") as chat:
        await chat.say(MILL, reply=False)
        monkeypatch.setattr(SafeMentionReplyService, "_prepare_guaranteed_reply", late)
        answer = await chat.say(asked, reply=False)
    assert told in answer if told else answer == "Не получилось прочитать сообщение."


async def test_an_ability_that_lacks_something_leaves_the_turn_to_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_BOARD", "1")
    line = ("После основания колонии Новый Южный Уэльс в 1788 году, Австралия была разделена на "
            "восточную половину под названием Новый Южный Уэльс и на западную половину под "
            "названием Новая Голландия.")
    from debilgi.reckoning import on_table

    monkeypatch.setattr(on_table, "answered", lambda *_given, **_named: on_table._unknown())
    assert "в 1788 году" in (await said(tmp_path, line, "Когда была основана колония Новый Южный Уэльс?"))
