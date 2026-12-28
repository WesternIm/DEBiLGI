"""What a message says is worked out once: after a restart it is looked up, not read anew."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.storage.database import Database


@pytest.fixture
async def database(tmp_path):
    db = Database(tmp_path / "events.sqlite3", Path(__file__).resolve().parents[2] / "migrations")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


async def told(database, *lines):
    events = tuple(Event(
        event_id=f"e{n}", guild_id=10, channel_id=20, actor_id=30, target_id=None,
        event_type=EventType.MESSAGE_CREATED,
        timestamp=datetime(2026, 7, 17, 12, tzinfo=UTC) + timedelta(minutes=n),
        payload={"content": line}, source="test") for n, line in enumerate(lines))
    for one in events:
        await EventRepository(database).append(one)
    return events


async def _kept(database):
    return {r["event_id"]: r["text"] for r in await database.fetchall(
        "SELECT event_id, text FROM language_read_lines")}


async def test_a_line_is_read_once_and_the_message_is_left_as_written(database):
    said = await told(database, "строка 0", "строка 1", "строка 2")
    read = []

    def reader(event):
        read.append(event.event_id)
        return event.payload["content"].upper()

    first = await PropositionMemory(database).lines_read(said, reader)
    again = await PropositionMemory(database).lines_read(said, reader)
    assert first == again == ("СТРОКА 0", "СТРОКА 1", "СТРОКА 2")
    assert sorted(read) == sorted(e.event_id for e in said)
    assert len(await _kept(database)) == 3
    await database.execute("DELETE FROM events WHERE event_id = ?", (said[0].event_id,))
    assert len(await _kept(database)) == 2


async def test_what_there_is_no_time_for_is_taken_as_written_and_not_kept(
        database, monkeypatch):
    monkeypatch.setattr("debilgi.language.proposition_memory._LOOKING_BACK", -1)
    said = await told(database, "Привет")
    assert await PropositionMemory(database).lines_read(said, lambda e: "Привет") == ("Привет",)
    assert await _kept(database) == {}
