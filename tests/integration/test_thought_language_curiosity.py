"""Я6 in the live reply path (``DEBILGI_THOUGHT_LANGUAGE``): a rare «что такое X?» after a
statement with one word nobody here speaks of. Built on the curiosity of 4.38."""

import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.communication import ResponseComposer
from debilgi.language.dialogue_learning import DialogueStructureLearning, exchange_analysis
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, USER, OTHER = 1, 10, 100, 101


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "ya6.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


@pytest.fixture
def language(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")


def event(text):
    return Event("e:s", GUILD, CHANNEL, USER, None, EventType.MESSAGE_CREATED, NOW,
                 {"message_id": 1, "content": text, "author_is_bot": False,
                  "bot_user_id": 7, "bot_mentioned": True}, "discord")


async def said(db, n, text, *, actor, ago):
    at = NOW - ago
    await EventRepository(db).append(Event(
        f"e:{n}", GUILD, CHANNEL, actor, None, EventType.MESSAGE_CREATED, at,
        {"message_id": zlib.crc32(n.encode()), "content": text, "author_is_bot": False,
         "bot_user_id": 7, "bot_mentioned": True}, "discord"))
    await db.execute(
        "INSERT INTO language_discourse_turns (guild_id,channel_id,message_id,actor_id,source_id,"
        "utterance_type,question_status,content,topics_json,observed_at,created_at) "
        "VALUES (?,?,?,?,?,'assertion','not_question',?,'[]',?,?)",
        (GUILD, CHANNEL, zlib.crc32(n.encode()), actor, f"e:{n}", text, at.isoformat(),
         at.isoformat()))


def row(operation, age=60.0):
    return SimpleNamespace(operation=operation, age=age, person=True, material=frozenset())


def boredom(*rows):
    return SimpleNamespace(rows=list(rows), half_life=3600.0, sensitivity=1.0)


async def plans(db, text, *, kind="self_report", ledger=None, irritation=None):
    structure = exchange_analysis(text)[0]
    context = SimpleNamespace(
        structure=structure, prompt=text, claim_result=None,
        turn_form=SimpleNamespace(addressed=True, kind=kind), affect_features=(), relation=None)
    planning = SimpleNamespace(proposals=())
    return await DialogueStructureLearning(db, None).curiosity_plans(
        event(text), context, planning, irritation=irritation,
        boredom=ledger if ledger is not None else boredom())


async def test_one_word_nobody_speaks_of_is_asked_about(db, language):
    await said(db, "a", "зашёл в магазин", actor=OTHER, ago=timedelta(days=1))
    (plan,) = await plans(db, "я купил квас в магазине")
    assert plan.operation == "curiosity" and plan.answer_slot == "что"
    assert {(d.role, d.argument.head.lemma) for d in plan.plan.claim.dependencies} == {
        ("subject", "квас"), ("predicate_complement", "что")}
    assert plan.premises[0].text == "квас"
    surfaces = ResponseComposer(exchange_analysis("я купил квас в магазине")[0]).compose(
        plan.plan, ())
    assert [s.text for s in surfaces] == ["Что квас?"]


async def test_nothing_is_asked_when_every_word_is_spoken_of(db, language):
    await said(db, "a", "зашёл в магазин за квасом", actor=OTHER, ago=timedelta(days=1))
    assert await plans(db, "я купил квас в магазине") == ()


async def test_nothing_is_asked_with_nothing_placed_around_the_word(db, language):
    # a new server or a turn of one noun: the gap is the agent's inexperience, not one word
    assert await plans(db, "я пью квас") == ()
    assert await plans(db, "я читаю журнал") == ()


async def test_two_unknown_words_are_not_asked_about(db, language):
    assert await plans(db, "я налил квас в стакан") == ()


async def test_never_two_of_its_own_questions_in_a_row(db, language):
    await said(db, "a", "зашёл в магазин", actor=OTHER, ago=timedelta(days=1))
    assert await plans(db, "я купил квас в магазине", ledger=boredom(row("curiosity"))) == ()


async def test_not_more_often_than_people_ask_back(db, language):
    # no question back of people is on record: after a first one, the share allows none
    await said(db, "a", "зашёл в магазин", actor=OTHER, ago=timedelta(days=1))
    assert await plans(db, "я купил квас в магазине",
                       ledger=boredom(row("answer", 30.0), row("curiosity", 90.0))) == ()


async def test_a_question_an_attack_or_a_name_is_not_asked_about(db, language):
    await said(db, "a", "зашёл в магазин", actor=OTHER, ago=timedelta(days=1))
    assert await plans(db, "ты купил квас в магазине", kind="question") == ()
    hostile = SimpleNamespace(hostile=("register:x",), value=0.9)
    assert await plans(db, "я купил квас в магазине", irritation=hostile) == ()
    assert await plans(db, "Иванова её фамилия") == ()


async def test_without_the_flag_a_statement_asks_nothing(db, monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    await said(db, "a", "зашёл в магазин", actor=OTHER, ago=timedelta(days=1))
    assert await plans(db, "я купил квас в магазине") == ()
