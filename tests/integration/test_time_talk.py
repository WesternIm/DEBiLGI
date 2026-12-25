"""Time in a whole talk: what was told goes before the files, a bare word is answer enough."""

import pytest

from tests.integration.test_scene_talk import chat  # noqa: F401


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TIME", "1")


@pytest.mark.parametrize("talk, answer", [
    (["Какой день после вторника?"], "Среда."),
    (["Сегодня вторник.", "Какой день будет послезавтра?"], "Четверг."),
    (["Что дольше, час или минута?"], "Час."),
    (["Сколько секунд в 3 минутах?"], "180 секунд."),
    (["Фильм начался в 18:30.", "Фильм шёл 2 часа.", "Когда закончился фильм?"], "20:30."),
    (["Рита пришла в 5 часов.", "Тимур пришёл в 7 часов.", "Кто пришёл раньше?"], "Рита."),
    (["Сколько дней от 25 февраля 2027 до 3 марта 2027?"], "6 дней."),
    (["После зумы идёт фыр.", "После фыра идёт зума.", "Что идёт перед зумой?"], "Фыр."),
])
async def test_time(chat, talk, answer):  # noqa: F811
    said = None
    for line in talk:
        said = await chat.say(line, reply=False)
    assert said == answer
