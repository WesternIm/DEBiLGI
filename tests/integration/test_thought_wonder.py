"""A question about what was just told, in the reply path (``DEBILGI_THOUGHT_WONDER``), and
questions taken as they were understood instead of being read a second time from their words."""

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from debilgi.events.models import Event, EventType
from debilgi.language.canonical_claims import Unknown, query_from_event, self_query
from debilgi.language.communication import ResponseComposer
from debilgi.language.dialogue_learning import (
    DialogueStructureLearning,
    ObservedDialogueForm,
    exchange_analysis,
    own_reactions,
)
from debilgi.language.generative_planner import plan_from_evidence, read_whole_question
from debilgi.language.planning import ReplyContext
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.wondering import Asked, AskedBook
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, USER, BOT = 1, 10, 100, 7
_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS",
          "FRAGMENTS", "READING", "WHOLE_LINE", "PARTS", "WONDER")

BOOK = AskedBook(
    {"работать": (
        Asked("direct_object", ("кто", "кто", "pronoun", ()), None, "instrumental", 9),
        Asked("location", ("где", "где", "adverb", ()), None, None, 8))},
    {}, {"работать": {"": 100, "direct_object": 20, "location": 20,
                       "direct_object|location": 5}}, 100)


@pytest.fixture(autouse=True)
def flags(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    BOOK.save(tmp_path / "learned" / "book.asks.json")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path / "learned"))


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "wonder.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


def event(text, bot_mentioned=True):
    return Event("e:s", GUILD, CHANNEL, USER, None, EventType.MESSAGE_CREATED, NOW,
                 {"message_id": 1, "content": text, "author_is_bot": False,
                  "bot_user_id": BOT, "bot_mentioned": bot_mentioned}, "discord")


def boredom(*operations):
    return SimpleNamespace(rows=[SimpleNamespace(
        operation=o, age=60.0, person=True, material=frozenset()) for o in operations],
        half_life=3600.0, sensitivity=1.0)


async def asked(db, text, *, ledger=None, irritation=None, addressed=True):
    context = SimpleNamespace(
        structure=exchange_analysis(text)[0], prompt=text, claim_result=None,
        turn_form=SimpleNamespace(addressed=addressed, kind="self_report"),
        affect_features=(), relation=None)
    found = await DialogueStructureLearning(db, None).curiosity_plans(
        event(text), context, SimpleNamespace(proposals=()), irritation=irritation,
        boredom=ledger or boredom())
    return [realize_thought(p.plan.claim)[0].text for p in found
            if any(e.startswith("wonder:") for e in p.plan.claim.evidence)]


async def test_what_people_ask_about_is_asked(db):
    assert await asked(db, "Я работаю в школе.") == ["Кем ты работаешь?"]
    assert await asked(db, "Я работаю врачом.") == ["Где ты работаешь?"]


async def test_what_the_rest_of_the_turn_told_is_not_asked(db):
    assert await asked(db, "Я работаю в школе. Я работаю учителем.") == []


async def test_it_does_not_question(db):
    """Never two questions in a row, never an attacker, never one who spoke to someone else."""
    assert await asked(db, "Я работаю в школе.", ledger=boredom("curiosity")) == []
    assert await asked(db, "Я работаю в школе.",
                       irritation=SimpleNamespace(hostile=True, value=1.0)) == []
    assert await asked(db, "Я работаю в школе.", addressed=False) == []


async def test_what_was_asked_before_is_not_asked_again(db):
    context = SimpleNamespace(
        structure=exchange_analysis("Я работаю в школе.")[0], prompt="Я работаю в школе.",
        claim_result=None, turn_form=SimpleNamespace(addressed=True, kind="self_report"),
        affect_features=(), relation=None)
    (plan,) = await DialogueStructureLearning(db, None).curiosity_plans(
        event("Я работаю в школе."), context, SimpleNamespace(proposals=()), boredom=boredom())
    columns = {r["name"]: r for r in await db.fetchall(
        "PRAGMA table_info(language_meaning_intentions)")}
    row = {n: (0 if "INT" in c["type"] or "REAL" in c["type"] else "x")
           for n, c in columns.items() if c["notnull"] and c["dflt_value"] is None}
    row |= {"guild_id": GUILD, "user_id": USER, "operation": "curiosity",
            "response_message_id": 5, "plan_json": json.dumps(
                asdict(plan.plan), ensure_ascii=False, default=str)}
    await db.execute("PRAGMA foreign_keys=OFF")
    await db.execute(
        f"INSERT INTO language_meaning_intentions ({','.join(row)}) "
        f"VALUES ({','.join('?' * len(row))})", tuple(row.values()))
    assert await asked(db, "Я работаю в школе.") == []


def test_a_question_is_looked_up_as_it_was_understood():
    query = query_from_event(event("Ты откуда?"))
    assert self_query(query) and query.requested_role is not None
    assert query_from_event(event("Кем ты работаешь?")).predicate == "работать"
    of_other = query_from_event(event("Кем работает Петя?"))
    assert not self_query(of_other)
    assert ("subject", "concept:петя") in of_other.arguments
    assert not self_query(query_from_event(event("Где я живу?")))


@pytest.mark.parametrize("question", [
    "Ты откуда?", "На каком факультете ты учишься?", "Какое у тебя хобби?"])
def test_a_question_to_the_agent_is_read_once(question):
    context = ReplyContext(prompt=question)
    assert read_whole_question(context) is not None


@pytest.mark.parametrize("question,limit", [
    ("Ты откуда?", "Я не знаю, откуда я."),
    ("Кем ты работаешь?", "Я не знаю, кем я работаю."),
    ("О чём ты мечтаешь?", "Я не знаю, о чём я мечтаю."),
])
def test_what_it_does_not_know_is_said_of_the_question_asked(question, limit):
    result = plan_from_evidence(ReplyContext(
        prompt=question, claim_result=Unknown(query_from_event(event(question)))))
    composer = ResponseComposer(exchange_analysis(question)[0])
    assert limit in [s.text for p in result.proposals for s in composer.compose(p.plan)]


def _form(component, meaning, word, recovery=False):
    return ObservedDialogueForm(
        ({"surface": word, "lemma": word, "binding": "literal", "part": "interjection"},),
        "statement", "self_report", "statement", ("e:1",), 2, 1.0, meaning=meaning,
        component=component, recovery_only=recovery)


def test_no_reply_is_put_together_from_pieces_of_other_peoples_questions():
    pieces = [_form("prefix", "tone", "и"), _form("core", "ask_cause", "почему"),
              _form("core", "slot_question", "какой")]
    plain = _form("reserve", "acknowledge", "ого", recovery=True)
    kept = own_reactions([*pieces, _form("core", "acknowledge", "вау"), plain], asked=False)
    assert [f.slots[0]["surface"] for f in kept if f.component == "core"] == ["вау"]
    assert not any(f.component == "prefix" for f in kept)
    # with nothing better the plain reaction kept in reserve is said, but not to a question
    (kept,) = own_reactions([*pieces, plain], asked=False)
    assert kept.component == "core" and not kept.recovery_only
    assert [f.component for f in own_reactions([*pieces, plain], asked=True)] == ["reserve"]
