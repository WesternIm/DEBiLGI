"""Joints found in a review (Dec 21).

- A hedged line («Наверное, Коля живёт в Омске») made claim projection fail: marks of how a
  thought was said («guess», «hedge:наверное») went into ``meaning_evidence.source_event_id``,
  which points to stored messages. Only stored messages are sources now.
- «Коля живёт в Омске» … «нет, Коля живёт в Томске»: each message named Коля a referent of its
  own, so the correction found nothing to put right. With ``DEBILGI_THOUGHT_REVISION`` one
  speaker's word about the same name in the same channel is about the same person."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.storage.database import Database

NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)
_READ = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "FRAGMENTS")


def msg(n, text, seconds=0, actor=99):
    return Event(f"discord:message:{n}", 1, 2, actor, None, EventType.MESSAGE_CREATED,
                 NOW + timedelta(seconds=seconds), {"content": text}, "test")


@pytest.fixture
async def memory(tmp_path):
    database = Database(tmp_path / "joints.sqlite3", Path("migrations"))
    await database.initialize()
    try:
        yield PropositionMemory(database, timezone=ZoneInfo("Asia/Almaty")), database
    finally:
        await database.close()


async def observe(memory, database, *events):
    for event in events:
        await EventRepository(database).append(event)
        await memory.observe(event)


async def test_a_hedged_line_is_kept_with_stored_sources_only(memory, monkeypatch):
    for flag in _READ:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    memory, database = memory
    await observe(memory, database, msg(1, "Наверное, Коля живёт в Омске"))
    sources = {r["source_event_id"] for r in await database.fetchall(
        "SELECT source_event_id FROM meaning_evidence")}
    assert sources <= {"discord:message:1"}


async def _supersedes(database):
    return await database.fetchall("SELECT * FROM meaning_supersedes")


async def test_a_correction_about_a_named_person_puts_the_earlier_word_right(memory, monkeypatch):
    for flag in (*_READ, "REVISION"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    memory, database = memory
    await observe(memory, database, msg(1, "Коля живёт в Омске"),
                  msg(2, "нет, Коля живёт в Томске", 30))
    assert len(await _supersedes(database)) == 1
    # another speaker's word about Коля is theirs: nothing of it is put right
    await observe(memory, database, msg(3, "Коля живёт в Омске", 60, actor=98),
                  msg(4, "нет, Коля живёт в Казани", 90))
    pairs = {(r["claim_id"], r["previous_claim_id"]) for r in await _supersedes(database)}
    claims = {r["claim_id"]: r["source_event_id"] for r in await database.fetchall(
        "SELECT claim_id, source_event_id FROM meaning_claims")}
    assert all(claims[p] != "discord:message:3" for _, p in pairs)


async def test_off_each_mention_stays_its_own(memory, monkeypatch):
    for flag in _READ:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_REVISION", raising=False)
    memory, database = memory
    await observe(memory, database, msg(1, "Коля живёт в Омске"),
                  msg(2, "нет, Коля живёт в Томске", 30))
    assert await _supersedes(database) == []


def test_a_question_with_its_own_verb_is_not_the_open_one(monkeypatch):
    from debilgi.language.request_focus import focus_request

    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    open_one = "ты любишь чай или кофе?"
    assert focus_request("что я люблю?", (), open_request=open_one).reason == "current_question"
    assert focus_request("а чай?", (), open_request=open_one).reason == (
        "open_request_continuation")
    assert focus_request("люблю?", (), open_request=open_one).reason == (
        "open_request_continuation")


def test_the_noun_after_an_asked_object_is_the_subject(monkeypatch):
    from debilgi.language.structured_utterance import analyze_structured_utterance

    monkeypatch.setenv("DEBILGI_THOUGHT_READING", "1")
    tokens = analyze_structured_utterance("Что любит дочь Оли?").tokens
    daughter = next(t for t in tokens if t.lemma == "дочь")
    assert daughter.semantic_role == "subject"
    assert dict(daughter.grammatical_features)["case"] == "nominative"
    # a word that reads as a preposition stays one («о книге»)
    tokens = analyze_structured_utterance("Что ты знаешь о кварце?").tokens
    assert next(t for t in tokens if t.surface == "о").part_of_speech == "preposition"


def test_a_place_is_no_word_of_approval(monkeypatch):
    from debilgi.cognition.affect import lexical_valence

    monkeypatch.setenv("DEBILGI_THOUGHT_READING", "1")
    lexical_valence.cache_clear()
    assert lexical_valence("я весь день сижу на работе") is None
    assert lexical_valence("это рабочий план") == 1.0
    lexical_valence.cache_clear()


@pytest.mark.parametrize("line", [
    "Все врачи умные. Олег врач.", "Все волки — звери. Рекс — волк.",
    "Все дубы — деревья. Кряж — дуб.", "Все розы — цветы. Алая — роза.",
])
async def test_a_rule_beside_its_fact_is_kept_as_much_as_alone(memory, monkeypatch, line):
    from debilgi.config import THOUGHT_FLAGS

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    memory, database = memory
    await observe(memory, database, msg(1, line))
    kept = await database.fetchall("SELECT thought_json FROM meaning_claims")
    assert len(kept) == 2
