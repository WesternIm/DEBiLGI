"""What is better depends on what one goes by; a quality itself is not weighed."""

import pytest

from debilgi.language import frames
from tests.integration.test_scene_talk import chat  # noqa: F401

_TWO = ["Рыжик быстрее Пушка.", "Пушок умнее Рыжика."]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_SCALES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_FRAMES", "1")


@pytest.mark.parametrize("talk, answer", [
    ([*_TWO, "Кто лучше?"], "Рыжик быстрее, а Пушок умнее. Смотря что важнее."),
    ([*_TWO, "Мне важнее ум.", "Кто лучше?"], "Пушок умнее."),
    ([*_TWO, "Мне важнее ум.", "Кто лучше?", "Почему?"],
     "Потому что Пушок умнее. Ты сказал «Мне важнее ум»."),
    ([*_TWO, "Кто умнее?"], "Пушок умнее."),
    (["Кляпс тяжелее дрюма.", "Что тяжелее?"], "Кляпс тяжелее."),
])
async def test_talk(chat, talk, answer):  # noqa: F811
    said = None
    for line in talk:
        said = await chat.say(line, reply=False)
    assert said == answer


@pytest.mark.parametrize("before, asked, answer", [
    ([*_TWO, "Для меня главное скорость."], "Кто лучше?", "Рыжик быстрее."),
    ([*_TWO, "Оля сказала, что главное скорость."], "Кто лучше?",
     "Рыжик быстрее, а Пушок умнее. Смотря что важнее."),
    ([*_TWO, "Мне важнее цена."], "Кто лучше?", None),  # (nothing was told of it)
    ([_TWO[0], "Рыжик умнее Пушка."], "Кто лучше?", "Рыжик быстрее и умнее."),
    ([_TWO[0], "Пушок быстрее Рыжика."], "Кто лучше?", None),  # (a circle has no first)
    (["Рыжик быстрее Пушка.", "Рыжик лучше Пушка."], "Кто лучше?", None),  # (it was told)
    (_TWO, "Кто сильнее?", None),
    (_TWO, "Кто живёт в лесу?", None),
    (["Рыжик спит."], "Кто лучше?", None),
    (["Стол дешевле дивана.", "Диван удобнее стола."], "Что мне взять?",
     "Стол дешевле, а диван удобнее. Смотря что важнее."),
])
def test_weighed(before, asked, answer):
    assert frames.answered(asked, before) == answer
