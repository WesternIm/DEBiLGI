"""Stage Н3: what a move costs with a person is the expected worth of their predicted reactions.
Flag ``DEBILGI_EXPECTED_UTILITY`` (on top of ``DEBILGI_THOUGHT_CONTENT``). With no experience the
worth of a reaction is the reception cost read as a worth, so the choice does not change."""

import json
import zlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.experience.meaning_intents import (
    MeaningIntentRepository,
    expected_reception,
    reception_cost,
)
from debilgi.storage.database import Database

NOW = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, USER = 1, 10, 100


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "n3.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


@pytest.fixture
def thought(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")


def message(n, text, *, guild=GUILD):
    return Event(f"e:{n}", guild, CHANNEL, USER, None, EventType.MESSAGE_CREATED, NOW,
                 {"message_id": zlib.crc32(n.encode()), "content": text, "author_is_bot": False,
                  "bot_user_id": 7, "bot_mentioned": True}, "discord")


async def rewarded_laugh(db, repository, n, reward):
    """A serious move of the agent, laughed at, and an explicit reward on the same turn."""
    plan = json.dumps({"claim": {"clause_kind": "statement"}})
    await EventRepository(db).append(message(f"p:{n}", "что такое солнце?"))
    await db.execute(
        """INSERT INTO language_meaning_intentions (intention_id, parent_intent_id,
           prompt_event_id, guild_id,
           channel_id, user_id, context_key, behavior_key, operation, plan_key, plan_json,
           expected_reward, sample_count, selection_json, state_json, created_at, status, reward,
           response_message_id, sent_at)
           VALUES (?, 'root', ?, ?, ?, ?, 'ctx', 'b', 'retrieve_proposition', 'p', ?, 0, 0,
                   '{}', '{}', ?, 'observed', ?, ?, ?)""",
        (f"i:{n}", f"e:p:{n}", GUILD, CHANNEL, USER, plan, NOW.isoformat(), reward,
         zlib.crc32(f"r:{n}".encode()), NOW.isoformat()))
    event = message(n, "ахахах")
    await EventRepository(db).append(event)
    prior = {"intention_id": f"i:{n}", "operation": "retrieve_proposition", "plan_json": plan}
    assert await repository.observe_person(event, prior, "conversation_continued") == "laughed"


def test_with_no_experience_the_worth_is_the_reception_cost():
    trust = {"laughed": 0.6, "continued": 0.3, "hostile": 0.1, "pressed": 0.5}
    for move in ("serious", "play", "counter"):
        value, parts = expected_reception(move, trust, {})
        assert value == pytest.approx(-reception_cost(move, trust))
        assert "pressed" not in parts  # weighed as `unclosed`, not twice


def test_experience_moves_the_worth_of_a_reaction():
    trust = {"laughed": 0.5}
    # three explicit +1 after laughter at a serious move: (-1*2 + 3) / (2 + 3) = 0.2
    value, parts = expected_reception("serious", trust, {("serious", "laughed"): (3.0, 3)})
    assert parts["laughed"]["worth"] == pytest.approx(0.2)
    assert value == pytest.approx(0.1)


async def test_the_worth_comes_from_explicit_rewards_after_the_reaction(db, thought, monkeypatch):
    repository = MeaningIntentRepository(db)
    for n in "12":
        await rewarded_laugh(db, repository, n, 1.0)
    now = message("now", "?")
    assert await repository.reaction_worths(now) == {("serious", "laughed"): (2.0, 2)}
    assert await repository.reaction_worths(message("x", "?", guild=2)) == {}

    # flag off: laughter at a serious move is a cost, as before
    monkeypatch.delenv("DEBILGI_EXPECTED_UTILITY", raising=False)
    assert (await repository.unwelcome_by_operation(now))["serious"] > 0
    # flag on: two rewarded laughs bring its worth from -1 to 0, so it costs nothing
    monkeypatch.setenv("DEBILGI_EXPECTED_UTILITY", "1")
    assert "serious" not in await repository.unwelcome_by_operation(now)


async def test_without_experience_the_flag_changes_nothing(db, thought, monkeypatch):
    repository = MeaningIntentRepository(db)
    for n in "12":
        await rewarded_laugh(db, repository, n, None)  # no explicit reward on these turns
    now = message("now", "?")
    monkeypatch.delenv("DEBILGI_EXPECTED_UTILITY", raising=False)
    before = await repository.unwelcome_by_operation(now)
    monkeypatch.setenv("DEBILGI_EXPECTED_UTILITY", "1")
    after = await repository.unwelcome_by_operation(now)
    assert before.keys() == after.keys() == {"serious"}
    assert after["serious"] == pytest.approx(before["serious"])
