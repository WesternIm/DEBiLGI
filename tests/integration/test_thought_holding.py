"""What a person says of themselves holds as long as people of the server show that place
holds (``DEBILGI_THOUGHT_HOLDING``): until people are seen to change a place, it holds until
the person says otherwise; a place two people changed holds as long as their changes took."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.normalizer import normalize_message_created
from debilgi.language.proposition_memory import ClaimQuery, PropositionMemory
from debilgi.storage.database import Database
from debilgi.events.repository import EventRepository

START = datetime(2026, 11, 14, 12, tzinfo=UTC)


async def _memory(tmp_path):
    database = Database(tmp_path / "holding.sqlite3", Path("migrations"))
    await database.initialize()
    return database, PropositionMemory(database), EventRepository(database)


async def _say(database, memory, events, n, actor, text, at):
    event = normalize_message_created(
        message_id=n, guild_id=1, channel_id=2, author_id=actor, created_at=at, content=text,
        bot_user_id=99, author_is_bot=False)
    await events.append(event)
    await memory.observe(event)
    return event


async def _holds(memory, actor, predicate, at):
    query = ClaimQuery(1, 2, actor, at.isoformat(), "query", predicate)
    return bool(getattr(await memory.query_claims(query), "claims", ()))


@pytest.mark.parametrize("on", [True, False])
async def test_a_place_holds_until_people_show_it_changes(tmp_path, monkeypatch, on):
    for flag in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_INFERENCE"):
        monkeypatch.setenv(flag, "1")
    if on:
        monkeypatch.setenv("DEBILGI_THOUGHT_HOLDING", "1")
    else:
        monkeypatch.delenv("DEBILGI_THOUGHT_HOLDING", raising=False)
    database, memory, events = await _memory(tmp_path)
    try:
        await _say(database, memory, events, 1, 10, "Я живу в Казани", START)
        day_later = START + timedelta(days=1)
        # no one was seen to change where they live: with the flag it holds a day later
        assert await _holds(memory, 10, "жить", day_later) == on
        # two people move from one place to another within two hours
        for n, actor in ((2, 20), (4, 30)):
            await _say(database, memory, events, n, actor, "Я сижу в офисе", START)
            await _say(database, memory, events, n + 1, actor, "Я сижу в кафе",
                       START + timedelta(hours=2))
        await _say(database, memory, events, 9, 10, "Я сижу в офисе", START + timedelta(hours=3))
        assert await _holds(memory, 10, "сидеть", START + timedelta(hours=3, minutes=30))
        # what people change in two hours does not hold for a day; where one lives still does
        assert not await _holds(memory, 10, "сидеть", START + timedelta(days=1))
        assert await _holds(memory, 10, "жить", START + timedelta(days=2)) == on
    finally:
        await database.close()


@pytest.mark.parametrize("on", [True, False])
async def test_what_is_told_of_others_holds_the_same_way(tmp_path, monkeypatch, on):
    """«Химия изучает вещества», «Петя работает врачом»: not gone after an hour; a place people
    change in two hours does not hold for a day, whoever it is told of."""
    for flag in ("LANGUAGE", "INFERENCE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_HOLDING", "1" if on else "0")
    database, memory, events = await _memory(tmp_path)
    try:
        await _say(database, memory, events, 1, 10, "Химия изучает вещества", START)
        await _say(database, memory, events, 2, 10, "Петя работает врачом", START)
        for predicate in ("изучать", "работать"):
            assert await _holds(memory, 10, predicate, START + timedelta(minutes=30))
            assert await _holds(memory, 10, predicate, START + timedelta(days=2)) == on
        for n, actor in ((3, 20), (5, 30)):
            await _say(database, memory, events, n, actor, "Я сижу в офисе", START)
            await _say(database, memory, events, n + 1, actor, "Я сижу в кафе",
                       START + timedelta(hours=2))
        await _say(database, memory, events, 7, 10, "Петя сидит в офисе",
                   START + timedelta(hours=3))
        assert await _holds(memory, 10, "сидеть", START + timedelta(hours=3, minutes=30))
        assert not await _holds(memory, 10, "сидеть", START + timedelta(days=1))
    finally:
        await database.close()
