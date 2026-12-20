"""(``DEBILGI_THOUGHT_KNOWLEDGE``) Each record of meaning knows where it came from and what it
rests on; what the person has since said otherwise of is the past, and what came from a message
they deleted is forgotten with all that rested only on it."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from debilgi.events.models import Event, EventType
from debilgi.events.normalizer import normalize_message_deleted
from debilgi.events.repository import EventRepository
from debilgi.language.generative_planner import standing_records
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import _record, extract_meanings
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def _said(*lines):
    return tuple(r for i, line in enumerate(lines) for r in extract_meanings(line, f"e{i}"))


def _cause(records):
    return next(r for r in records if r.kind == "cause")


def test_a_cause_the_person_since_said_otherwise_of_is_the_past():
    told = _said("я не могу уснуть, потому что пью кофе")
    now = tuple(r for r in extract_meanings("я теперь не пью кофе", "later") if r.kind == "fact")
    times = {r.meaning_id: "2026-12-20T10:00:00" for r in told}
    times |= {r.meaning_id: "2026-12-20T11:00:00" for r in now}
    standing = standing_records((*told, *now), times)
    assert all(r.kind != "cause" for r in standing)
    # said before, not since: the cause stands
    earlier = {**times, **{r.meaning_id: "2026-12-20T09:00:00" for r in now}}
    assert _cause(standing_records((*told, *now), earlier)) == _cause(told)
    # what they said and is no longer kept as now counts too, unless its message is deleted
    said = tuple(("2026-12-20T11:00:00", t, "later") for r in now for t in r.conclusions)
    assert all(r.kind != "cause" for r in standing_records(told, times, frozenset(), said))
    assert _cause(standing_records(told, times, frozenset({"later"}), said)) == _cause(told)


def test_a_yes_to_a_supposition_is_not_made_the_past_by_what_is_said_now():
    told = _said("я не могу уснуть, потому что пью кофе")
    yes = replace(_record("yes", "да", "cause", *[(t,) for t in _cause(
        _said("я не пью кофе, потому что могу уснуть")).premises],
        (_cause(told).conclusions[0],)), origin="supposed")
    now = tuple(r for r in extract_meanings("я пью кофе", "later") if r.kind == "fact")
    times = {yes.meaning_id: "2026-12-20T10:00:00"}
    times |= {r.meaning_id: "2026-12-20T11:00:00" for r in now}
    assert yes in standing_records((yes, *now), times)


def test_what_rested_on_a_deleted_message_is_forgotten_with_it():
    told = _said("я не сплю, потому что не могу уснуть")
    cause = _cause(told)
    guessed = replace(_record("yes", "да", "cause", cause.premises, cause.conclusions),
                      origin="confirmed", rests_on=(cause.meaning_id,))
    assert guessed in standing_records((*told, guessed), {}, frozenset())
    assert standing_records((*told, guessed), {}, frozenset({cause.source_event_id})) == ()
    # the same meaning said again on its own stands without the deleted one
    again = _cause(_said("x", "я не сплю, потому что не могу уснуть"))
    assert standing_records((*told, guessed, again), {}, frozenset({cause.source_event_id})) == (
        guessed, again)


def _message(event_id, text, at):
    return Event(event_id, 1, 2, 3, None, EventType.MESSAGE_CREATED, at, {"content": text},
                 "test")


async def _memory_with(tmp_path, items):
    database = Database(tmp_path / "knowledge.sqlite3", MIGRATIONS)
    await database.initialize()
    memory = PropositionMemory(database)
    for item in items:
        await EventRepository(database).append(item)
        await memory.observe(item)
    return database, memory


async def test_memory_keeps_only_what_stands_now(tmp_path, monkeypatch):
    database, memory = await _memory_with(tmp_path, (
        _message("discord:message:1", "я не могу уснуть, потому что пью кофе",
                 NOW - timedelta(hours=3)),
        _message("discord:message:2", "я теперь не пью кофе", NOW - timedelta(hours=1))))
    try:
        question = _message("discord:message:3", "почему я не могу уснуть?", NOW)
        monkeypatch.delenv("DEBILGI_THOUGHT_KNOWLEDGE", raising=False)
        assert any(r.kind == "cause" for r in await memory.learned_meanings(question))
        monkeypatch.setenv("DEBILGI_THOUGHT_KNOWLEDGE", "1")
        assert not any(r.kind == "cause" for r in await memory.learned_meanings(question))
    finally:
        await database.close()


async def test_memory_forgets_a_deleted_message(tmp_path, monkeypatch):
    database, memory = await _memory_with(tmp_path, (
        _message("discord:message:1", "я не могу уснуть, потому что пью кофе",
                 NOW - timedelta(hours=3)),))
    try:
        await EventRepository(database).append(normalize_message_deleted(
            message_id=1, guild_id=1, channel_id=2, author_id=3,
            observed_at=NOW - timedelta(hours=2)))
        question = _message("discord:message:3", "почему я не могу уснуть?", NOW)
        monkeypatch.delenv("DEBILGI_THOUGHT_KNOWLEDGE", raising=False)
        assert any(r.kind == "cause" for r in await memory.learned_meanings(question))
        monkeypatch.setenv("DEBILGI_THOUGHT_KNOWLEDGE", "1")
        assert await memory.learned_meanings(question) == ()
    finally:
        await database.close()
