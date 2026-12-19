"""Я7 in the live reply (``DEBILGI_THOUGHT_IMAGE``): where the server's word images tell what a
word nobody here speaks of may be, the agent asks to confirm its guess («Квас напиток?») rather
than «что такое квас?»; a person's yes to such a guess is counted, in the night, as what that
person said the word is."""

import json
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import distributional
from debilgi.language.communication import ResponseComposer
from debilgi.language.dialogue_learning import DialogueStructureLearning, exchange_analysis
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, USER = 1, 10, 100


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "ya7.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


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


async def plans(db, text):
    structure = exchange_analysis(text)[0]
    context = SimpleNamespace(
        structure=structure, prompt=text, claim_result=None,
        turn_form=SimpleNamespace(addressed=True, kind="self_report"), affect_features=(),
        relation=None)
    return await DialogueStructureLearning(db, None).curiosity_plans(
        event(text), context, SimpleNamespace(proposals=()), irritation=None,
        boredom=SimpleNamespace(rows=[], half_life=3600.0, sensitivity=1.0))

WORLD = (
    "Петя пьёт сок утром.", "Оля наливает сок в стакан.", "Сок — это напиток.",
    "Ваня пьёт компот утром.", "Катя наливает компот в стакан.", "Компот — это напиток.",
    "Дима пьёт морс утром.", "Лена наливает морс в стакан.", "Морс — это напиток.",
    "Петя ест яблоко на кухне.", "Оля моет яблоко под краном.", "Яблоко — это фрукт.",
    "Ваня ест грушу на кухне.", "Катя моет грушу под краном.", "Груша — это фрукт.",
)


@pytest.fixture
def images_on(monkeypatch, tmp_path):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_IMAGE", "1")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path / "vectors"))


def night(*answers):
    images, kinds = distributional.build_images(WORLD, answers)
    distributional._save_images(distributional.images_path(GUILD), images, kinds)


async def test_a_word_the_images_place_is_asked_about_as_a_guess(db, images_on):
    night()
    await said(db, "a", "взял стакан", actor=101, ago=timedelta(days=1))
    (plan,) = await plans(db, "я налил квас в стакан")
    claim = plan.plan.claim
    assert {(d.role, d.argument.head.lemma) for d in claim.dependencies} == {
        ("subject", "квас"), ("predicate_complement", "напиток")}
    assert "clarify:guess" in claim.evidence
    assert any(p.kind == "image_guess" for p in plan.premises)
    surfaces = ResponseComposer(exchange_analysis("я налил квас в стакан")[0]).compose(
        plan.plan, ())
    assert [s.text for s in surfaces] == ["Квас напиток?"]


async def test_with_no_guess_the_question_stays_open(db, images_on):
    night()
    await said(db, "a", "зашёл в магазин", actor=101, ago=timedelta(days=1))
    (plan,) = await plans(db, "я купил плед в магазине")
    assert {(d.role, d.argument.head.lemma) for d in plan.plan.claim.dependencies} == {
        ("subject", "плед"), ("predicate_complement", "что")}


async def test_without_the_night_count_the_question_stays_open(db, images_on):
    await said(db, "a", "взял стакан", actor=101, ago=timedelta(days=1))
    (plan,) = await plans(db, "я налил квас в стакан")
    assert ("predicate_complement", "что") in {
        (d.role, d.argument.head.lemma) for d in plan.plan.claim.dependencies}


async def test_flag_off_the_images_are_not_read(db, images_on, monkeypatch):
    night()
    monkeypatch.delenv("DEBILGI_THOUGHT_IMAGE")
    await said(db, "a", "взял стакан", actor=101, ago=timedelta(days=1))
    (plan,) = await plans(db, "я налил квас в стакан")
    assert "clarify:guess" not in plan.plan.claim.evidence


async def test_a_yes_to_a_guess_is_what_that_person_said_the_word_is(db, images_on):
    asked = (NOW - timedelta(minutes=5)).isoformat()
    await said(db, "p", "привет", actor=USER, ago=timedelta(minutes=6))
    for intention, user, reply in (("i1", USER, "да, вкусный"), ("i2", 102, "нет")):
        await db.execute(
            "INSERT INTO language_meaning_intentions (intention_id,parent_intent_id,"
            "prompt_event_id,guild_id,channel_id,user_id,context_key,behavior_key,operation,"
            "plan_key,plan_json,expected_reward,sample_count,selection_json,state_json,status,"
            "response_message_id,sent_at,created_at) VALUES (?,'p','e:p',?,?,?,'k','b',"
            "'curiosity','p',?,0,0,'{}','{}','sent',?,?,?)",
            (intention, GUILD, CHANNEL, user, json.dumps({"claim": {
                "evidence": ["clarify:guess"], "dependencies": [
                    {"role": "subject", "argument": {"head": {"lemma": "квас"}}},
                    {"role": "predicate_complement",
                     "argument": {"head": {"lemma": "напиток"}}}]}}), user, asked, asked))
        await said(db, f"r{intention}", reply, actor=user, ago=timedelta(minutes=4))
    assert await distributional.guess_answers(db, GUILD) == [("квас", "напиток")]
    _, kinds = await distributional.rebuild_images(db, GUILD)
    assert kinds["квас"]["напиток"] == 1
    assert distributional.images_for_guild(GUILD)[1]["квас"]["напиток"] == 1
