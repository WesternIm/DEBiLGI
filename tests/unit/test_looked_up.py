"""What nobody here told is looked for in an encyclopedia; of the talk nothing else goes out."""

import asyncio

import pytest

from debilgi import config
from debilgi.knowledge import looked_up
from debilgi.knowledge.looked_up import Page, what_to_look_for
from debilgi.knowledge.wikipedia import WikipediaClient

# (Russian Wikipedia, «Озеро Имандра» and «Умбозеро», first lines)
IMANDRA = Page("Имандра", "https://ru.wikipedia.org/wiki/Имандра", (
    "Имандра — озеро на юго-западе Кольского полуострова в Мурманской области. "
    "Площадь озера составляет 876 км². Наибольшая глубина озера равна 67 метрам. "
    "На берегу озера расположен город Мончегорск."))


@pytest.fixture(autouse=True)
def _thinks(monkeypatch):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("asked", [
    "Где живёт Маша?", "Как меня зовут?", "Сколько лет моей маме?", "Что ты любишь?",
    "Чей телефон 8 701 555 12 34?", "Чья почта masha@example.com?", "Где работает Иванов?",
    "Что делает Кода?", "Как дела?", "Когда он родился?", "Я устал."])
def test_what_is_of_people_here_does_not_go_out(asked):
    assert what_to_look_for(asked, ["Иванов мой сосед.", "Маша живёт в Омске."], ["Кода"]) is None


@pytest.mark.parametrize(("asked", "words"), [
    ("Какова глубина озера Има́ндра?", "Какова глубина озера Имандра"),
    ("Кто такие гунны?", "Кто такие гунны"),
    ("Когда родился Александр Пушкин?", "Когда родился Александр Пушкин")])
def test_only_the_words_of_the_question_go_out(asked, words):
    assert what_to_look_for(asked, ["Маша живёт в Омске."], ["Кода"]) == words


def test_the_answer_says_how_sure_it_is_and_where_it_stands():
    asked = []

    class Source:
        async def pages(self, query, *, limit=1):
            asked.append(query)
            return (IMANDRA,)

    said = asyncio.run(looked_up.answered(
        "Какой город расположен на берегу озера Имандра?", Source(), ["Маша живёт в Омске."]))
    assert asked == ["Какой город расположен на берегу озера Имандра"]
    assert "Мончегорск" in said.found.text
    assert "В Википедии, «Имандра»" in said.said() and said.said().endswith(IMANDRA.url)
    assert not said.said().startswith("Мончегорск")
    assert asyncio.run(looked_up.answered("Где живёт Маша?", Source())) is None
    assert len(asked) == 1


def test_pages_come_whole_and_a_list_of_meanings_is_none(monkeypatch):
    client, asked = WikipediaClient(), []

    async def answer(parameters):
        asked.append(parameters)
        if parameters.get("list") == "search":
            return {"query": {"search": [{"title": "Имандра (значения)"}, {"title": "Имандра"}]}}
        title = parameters["titles"]
        page = {"title": title, "extract": f"{title} — озеро."}
        return {"query": {"pages": [page | (
            {"pageprops": {"disambiguation": ""}} if "значения" in title else {})]}}

    monkeypatch.setattr(client, "_asked", answer)
    pages = asyncio.run(client.pages("глубина озера Имандра"))
    assert [(p.title, p.text) for p in pages] == [("Имандра", "Имандра — озеро.")]
    assert pages[0].url.startswith("https://ru.wikipedia.org/wiki/%D0%98")
    assert asked[0]["srsearch"] == "глубина озера Имандра"
