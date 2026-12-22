from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.assertion_experience import (
    AssertionExperienceRepository,
    explicit_feedback,
)
from debilgi.storage.database import Database

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
NOW = datetime(2026, 9, 9, tzinfo=UTC)


def message(text, index=0, *, bot=False, reference=None):
    return Event(
        event_id=f"event:{index}",
        guild_id=1,
        channel_id=10,
        actor_id=123 if bot else 100,
        target_id=100 if bot else 123,
        event_type=EventType.MESSAGE_REPLIED,
        timestamp=NOW + timedelta(seconds=index),
        payload={
            "content": text,
            "author_is_bot": bot,
            "bot_user_id": 123,
            "reply_to_message_id": reference,
        },
        source="discord",
    )


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "experience.sqlite3", MIGRATIONS)
    await database.initialize()
    try:
        yield database
    finally:
        await database.close()


async def feedback(db, text, index=3, *, reference=1000, **changes):
    event = replace(message(text, index, reference=reference), **changes)
    await EventRepository(db).append(event)
    await AssertionExperienceRepository(db).observe_feedback(event)
    return event


def test_negative_question_requires_explicit_interpretation_feedback():
    assert explicit_feedback("да", negated_question=True) is None
    assert explicit_feedback("нет", negated_question=True) is None
    assert explicit_feedback("да, именно это", negated_question=True) is True
    assert explicit_feedback("нет, не это", negated_question=True) is False
    assert explicit_feedback("да 😂", negated_question=False) is None
