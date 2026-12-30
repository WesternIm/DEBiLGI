"""In the chat: what was told here answers first, and only what is not known is looked for."""

from debilgi.knowledge.looked_up import Page
from tests.integration.test_scene_talk import chat  # noqa: F401
from tests.unit.test_looked_up import IMANDRA


class _Shelf:
    def __init__(self, *pages: Page) -> None:
        self.given, self.asked = pages, []

    async def pages(self, query, *, limit=1):
        self.asked.append(query)
        return self.given[:limit]


async def test_what_is_told_here_goes_before_and_nothing_of_it_goes_out(chat, monkeypatch):  # noqa: F811
    for flag in ("BOARD", "TURN_SCOPE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    shelf = chat.bot.reply_service._encyclopedia = _Shelf(IMANDRA)
    await chat.say("Маша живёт в Омске.")
    assert "омск" in (await chat.say("Где живёт Маша?")).casefold()
    await chat.say("Где учится Маша?")
    await chat.say("Как меня зовут?")
    assert shelf.asked == []
    said = await chat.say("Какой город расположен на берегу озера Имандра?")
    assert "Мончегорск" in said and IMANDRA.url in said
    assert shelf.asked == ["Какой город расположен на берегу озера Имандра"]


async def test_no_network_is_no_silence(chat):  # noqa: F811
    class Broken:
        async def pages(self, query, *, limit=1):
            raise OSError("no network")

    asked = "Какой город стоит на берегу Имандры?"
    alone = await chat.say(asked)
    chat.bot.reply_service._encyclopedia = Broken()
    assert await chat.say(asked) == alone
