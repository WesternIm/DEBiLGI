"""A bare answer to the question just put to the speaker is kept as the speaker's fact
(``DEBILGI_THOUGHT_FRAGMENTS``): «Ты замужем?» — «Нет», asked by the agent or by a person."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import structured_utterance
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import parse_proposition
from debilgi.storage.database import Database

NOW = datetime(2026, 9, 18, 12, tzinfo=UTC)
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
BOT = 99


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def flags(monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "FRAGMENTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def turn(event_id, actor, text, seconds, *, bot=False, message_id=None):
    payload = {"content": text, "bot_user_id": BOT}
    if bot:
        payload["author_is_bot"] = True
    if message_id is not None:
        payload["message_id"] = message_id
    return Event(event_id, 1, 2, actor, None, EventType.MESSAGE_CREATED,
                 NOW - timedelta(seconds=seconds), payload, "test")


async def remembered(tmp_path, turns):
    database = Database(tmp_path / "fragments.sqlite3", MIGRATIONS)
    await database.initialize()
    memory = PropositionMemory(database)
    repository = EventRepository(database)
    for item in turns:
        await repository.append(item)
        await memory.observe(item)
    await memory.restore_from_events()
    return database, memory


def shape(report):
    t = report.thought
    return (t.negated, t.predicate.lemma, [(d.role, d.argument.head.lemma) for d in t.dependencies])


async def test_a_bare_no_to_the_agents_question_is_kept(tmp_path, flags):
    database, memory = await remembered(tmp_path, (
        turn("q", BOT, "Ты замужем?", 60, bot=True, message_id=1),
        turn("a", 3, "Нет", 59),
    ))
    try:
        current = replace(turn("now", 3, "Я замужем?", 0))
        reports = await memory.relevant_dialogue_reports(current, "Я замужем?")
        assert [(r.question_event_id, r.answer_event_id) for r in reports] == [("q", "a")]
        assert shape(reports[0]) == (
            True, "быть", [("subject", "ты"), ("predicate_complement", "замужем")])
        # it is a claim of the speaker about the speaker, said «не»
        claims = await database.fetchall(
            "SELECT speaker_id, subject_ref, polarity, source_kind FROM meaning_claims "
            "WHERE source_event_id = 'a'")
        assert [tuple(c) for c in claims] == [(3, "discord:user:3", -1, "self_report")]
        # the fact is the speaker's alone
        assert await memory.relevant_dialogue_reports(
            replace(current, actor_id=4), "Я замужем?") == ()
    finally:
        await database.close()


async def test_a_bare_answer_to_a_persons_question_is_kept(tmp_path, flags):
    database, memory = await remembered(tmp_path, (
        turn("q", 5, "Ты откуда?", 60),
        turn("a", 3, "Из Москвы", 50),
    ))
    try:
        current = turn("now", 3, "Откуда я?", 0)
        reports = await memory.relevant_dialogue_reports(current, "Я из Москвы?")
        assert [shape(r) for r in reports] == [
            (False, "быть", [("subject", "ты"), ("location", "москва")])]
        claims = await database.fetchall(
            "SELECT speaker_id, subject_ref, polarity FROM meaning_claims "
            "WHERE source_event_id = 'a'")
        assert [tuple(c) for c in claims] == [(3, "discord:user:3", 1)]
        # the asker said nothing of themselves
        assert await memory.relevant_dialogue_reports(
            replace(current, actor_id=5), "Я из Москвы?") == ()
    finally:
        await database.close()


async def test_what_is_not_an_answer_is_not_kept(tmp_path, flags):
    database, memory = await remembered(tmp_path, (
        turn("q1", 5, "Я тебе нравлюсь?", 300),
        turn("a1", 3, "Да", 290),  # the asker's own side would name the agent
        turn("q2", 5, "Какая твоя мечта?", 200),
        turn("a2", 3, "Привет", 190),  # a greeting answers nothing
        turn("q3", 3, "Ты замужем?", 100),
        turn("a3", 3, "Нет", 90),  # one's own question is not answered
    ))
    try:
        rows = await database.fetchall("SELECT answer_event_id FROM language_dialogue_reports")
        assert rows == []
    finally:
        await database.close()


async def test_off_nothing_new_is_kept(tmp_path, monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_FRAGMENTS", raising=False)
    database, _ = await remembered(tmp_path, (
        turn("q", BOT, "Ты замужем?", 60, bot=True, message_id=1),
        turn("a", 3, "Нет", 59),
        turn("q2", 5, "Ты откуда?", 40),
        turn("a2", 3, "Из Москвы", 30),
    ))
    try:
        assert await database.fetchall("SELECT 1 FROM language_dialogue_reports") == []
    finally:
        await database.close()


async def test_the_speakers_clauses_of_a_longer_line_are_kept(tmp_path, flags):
    database, _ = await remembered(tmp_path, (
        turn("a", 3, "Работаю сварщиком, уже лет 5", 60),
        turn("b", 3, "Мой брат Петя живёт в Туле", 50),
        turn("c", 3, "Ходил на концерт, народу была тьма", 40),
    ))
    try:
        rows = await database.fetchall(
            "SELECT source_event_id, predicate FROM meaning_claims ORDER BY source_event_id, "
            "predicate")
        # «народу была тьма» says nothing of the speaker or of anyone named
        assert [tuple(r) for r in rows] == [("a", "работать"), ("b", "быть"), ("b", "жить")]
    finally:
        await database.close()
