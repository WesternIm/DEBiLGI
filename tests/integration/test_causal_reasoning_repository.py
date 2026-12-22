"""Persistence and inference tests for the causal graph."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.language.causal_reasoning import (
    CausalReasoningRepository,
)
from debilgi.storage.database import Database

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = PROJECT_ROOT / "migrations"
NOW = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "causal.sqlite3", MIGRATIONS)
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


def event(event_id: str, content: str) -> Event:
    return Event(
        event_id=event_id,
        guild_id=1,
        channel_id=10,
        actor_id=100,
        target_id=None,
        event_type=EventType.MESSAGE_CREATED,
        timestamp=NOW,
        payload={"content": content, "author_is_bot": False},
        source="test",
    )


async def test_rebuild_is_idempotent_for_the_same_event(database: Database) -> None:
    repository = CausalReasoningRepository(database)
    observed = event("cause:7", "Лампа перегорела, поэтому свет погас.")
    await repository.observe(observed)
    await repository.observe(observed)

    row = await database.fetchone(
        "SELECT positive_evidence FROM language_causal_links"
    )
    evidence = await database.fetchone(
        "SELECT COUNT(*) AS count FROM language_causal_evidence"
    )
    assert row is not None and int(row["positive_evidence"]) == 1
    assert evidence is not None and int(evidence["count"]) == 1
