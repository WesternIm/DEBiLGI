"""The hoard of unsaid thoughts (``DEBILGI_THOUGHT_UNSAID``) kept in the night holes."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.cognition.continuous import ContinuousCognitionService
from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.response_trace import ResponseTraceRepository
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 21, 10, tzinfo=UTC)


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "unsaid.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


def event(n, text):
    return Event(f"unsaid:{n}", 1, 2, 3, 9, EventType.MESSAGE_CREATED,
                 NOW + timedelta(seconds=n),
                 {"message_id": n, "bot_user_id": 9, "bot_mentioned": True,
                  "content": text, "author_is_bot": False}, "discord")


async def silent(db, item, why="no_observed_social_form"):
    await EventRepository(db).append(item)
    trace = ResponseTraceRepository(db)
    await trace.begin(item, prompt=str(item.payload["content"]))
    await trace.step(item.event_id, stage="intent", component="move_families", status="read",
                     summary="moves", details={"missing": ["reaction", "stance"]})
    await trace.step(item.event_id, stage="recovery", component="productive_only_policy",
                     status="withheld", summary="silent", details={"reason": why})
    await trace.finish(item.event_id, status="withheld", final_text=None)


@pytest.fixture
def unsaid_on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_UNSAID", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")


async def test_a_silent_turn_keeps_what_was_unsaid(db, unsaid_on):
    service = ContinuousCognitionService(db, clock=lambda: NOW)
    item = event(1, "Маша встретила Олю.")
    await silent(db, item)
    assert await service.capture_sleep_gap(item.event_id) == 1
    row = await db.fetchone("SELECT details_json FROM continuous_cognition_gaps")
    unsaid = json.loads(row[0])["unsaid"]
    assert unsaid["why"] == "no_observed_social_form"
    assert unsaid["heard_shape"] == "statement:встретить:direct_object+subject"
    assert unsaid["missing"] == ["reaction", "stance"]


async def test_the_hoard_groups_by_shape_without_names(db, unsaid_on):
    service = ContinuousCognitionService(db, clock=lambda: NOW)
    for n, text in ((1, "Маша встретила Олю."), (2, "Петя встретил Васю."),
                    (3, "Дракон встретил рыцаря.")):
        item = event(n, text)
        await silent(db, item)
        await service.capture_sleep_gap(item.event_id)
    (group,) = await service.unsaid_thoughts(1)
    assert group["shape"] == "statement:встретить:direct_object+subject"
    assert group["count"] == 3
    assert group["why"] == {"no_observed_social_form": 3}


async def test_off_keeps_nothing_more(db, monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_UNSAID", raising=False)
    service = ContinuousCognitionService(db, clock=lambda: NOW)
    item = event(1, "Маша встретила Олю.")
    await silent(db, item)
    assert await service.capture_sleep_gap(item.event_id) == 1
    row = await db.fetchone("SELECT details_json FROM continuous_cognition_gaps")
    assert "unsaid" not in json.loads(row[0])
    assert await service.unsaid_thoughts(1) == ()


async def test_a_line_the_ear_cannot_read_is_kept_apart(db, unsaid_on):
    service = ContinuousCognitionService(db, clock=lambda: NOW)
    item = event(1, "аузын жап")
    await silent(db, item)
    await service.capture_sleep_gap(item.event_id)
    (group,) = await service.unsaid_thoughts(1)
    assert group["shape"].startswith("unread:")
