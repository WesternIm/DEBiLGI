"""Answers on records in the live reply (``DEBILGI_THOUGHT_ANSWER``, with
``DEBILGI_THOUGHT_INFERENCE``): a question about someone else is answered on what the asker
told in this channel, and with ``DEBILGI_THOUGHT_RULES`` on the rules this server's people
showed, a guess said with their word for not being sure."""

import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.discord.replies import _reads_back
from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.generative_planner import _plan_on_records, reader_goal
from debilgi.language.planning import ReplyContext
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import MeaningRecord, read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, ASKER = 1, 10, 100


@pytest.fixture
def answering(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_ANSWER", "1")


def records(*lines):
    return tuple(MeaningRecord(f"m{i}", f"e{i}", line, "fact", (), tuple(read_thoughts(
        line, perspective="user"))) for i, line in enumerate(lines))


def plan(question, held, **more):
    context = ReplyContext(prompt=question.lower(), written_prompt=question,
                           meaning_records=held, **more)
    return _plan_on_records(context, reader_goal(analyze_structured_utterance(question)))


def said(proposal):
    from debilgi.language.productive_nlg import realize_thought

    return realize_thought(proposal.plan.claim, limit=1)[0].text


def test_a_question_about_someone_is_answered_on_the_askers_records(answering):
    (proposal,) = plan("Кем работает брат подруги Иры?", records(
        "Оля — подруга Иры.", "Петя — брат Оли.", "Петя работает врачом."))
    assert proposal.operation == "infer_on_records"
    assert said(proposal) == "Брат подруги Иры работает врачом."
    assert {p.evidence_id for p in proposal.premises} == {"m0", "m1", "m2"}


def test_no_record_no_plan(answering):
    assert plan("Где живёт брат Оли?", records("Петя — брат Оли.")) == ()


def test_a_question_about_me_or_you_is_not_this_ones(answering, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TAUGHT", "0")  # (it was told where it lives)
    assert plan("Где ты живёшь?", records("Петя живёт в Туле.")) == ()


def test_a_guess_is_said_only_with_a_word_people_use(answering, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_RULES", "1")
    from tests.integration.test_thought_rules import SON, learn

    rules = learn(SON[:1])
    held = records("Антон — брат Лены.", "Лена — дочь Наташи.", "Антон живёт в Омске.")
    assert plan("Где живёт сын Наташи?", held, learned_rules=rules) == ()
    (proposal,) = plan("Где живёт сын Наташи?", held, learned_rules=rules,
                       hedges=(("кажется", 2),))
    assert said(proposal) == "Кажется, сын Наташи живёт в Омске."


def test_the_flag_off_plans_nothing(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_ANSWER", raising=False)
    assert plan("Где живёт брат Оли?", records("Петя — брат Оли.", "Петя живёт в Туле.")) == ()


def test_the_surface_reads_back_as_the_planned_thought(answering):
    (proposal,) = plan("Где живёт брат Оли?", records("Петя — брат Оли.", "Петя живёт в Туле."))
    assert _reads_back("Брат Оли живёт в Туле.", proposal.plan.claim)
    assert not _reads_back("Брат Иры живёт в Туле.", proposal.plan.claim)


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "answer.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


def message(n, text, actor, ago):
    return Event(f"e:{n}", GUILD, CHANNEL, actor, None, EventType.MESSAGE_CREATED, NOW - ago,
                 {"message_id": zlib.crc32(n.encode()), "content": text, "author_is_bot": False,
                  "bot_user_id": 7, "bot_mentioned": True}, "discord")


async def tell(db, memory, n, text, actor, ago):
    event = message(n, text, actor, ago)
    await EventRepository(db).append(event)
    await memory.observe(event)
    return event


async def test_people_of_the_server_teach_a_rule_and_their_word_for_not_sure(answering, db,
                                                                            monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_RULES", "1")
    memory = PropositionMemory(db)
    said = [(201, "Серёжа — брат Веры.", "Вера — дочь Бори.", "Серёжа — сын Бори.", 3),
            (202, "Рома — брат Юли.", "Юля — дочь Гали.", "Рома — сын Гали.", 3),
            (203, "Егор — брат Нины.", "Нина — дочь Зои.", "Егор — сын Зои.", 2)]
    for actor, first, second, words, days in said:
        for i, text in enumerate((first, second, words)):
            await tell(db, memory, f"{actor}:{i}", text, actor,
                       timedelta(days=days, minutes=10 - i))
    await db.execute(
        "INSERT INTO language_discourse_turns (guild_id,channel_id,message_id,actor_id,source_id,"
        "utterance_type,question_status,content,topics_json,observed_at,created_at) "
        "VALUES (?,?,?,?,?,'assertion','not_question',?,'[]',?,?)",
        (GUILD, CHANNEL, 1, 204, "e:201:0", "Наверное, Гоша дома.",
         (NOW - timedelta(days=1)).isoformat(), (NOW - timedelta(days=1)).isoformat()))
    asking = message("q", "Где живёт сын Наташи?", ASKER, timedelta(0))
    (rule,) = await memory.server_rules(asking)
    assert rule.confirmed and rule.support == 3
    assert await memory.server_hedges(asking) == (("наверное", 1),)
    other = Event("e:x", GUILD + 1, CHANNEL, ASKER, None, EventType.MESSAGE_CREATED, NOW, {}, "d")
    assert await memory.server_rules(other) == ()


async def test_a_new_server_still_hears_a_guess_as_a_guess(answering, db, monkeypatch):
    """Nobody there has said «наверное» yet: the guess is not kept back for want of the word."""
    memory, asking = PropositionMemory(db), message("q", "Петя дома?", ASKER, timedelta(0))
    monkeypatch.setenv("DEBILGI_THOUGHT_RULES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_PARTS", "1")
    assert await memory.server_hedges(asking) == (("наверное", 1),)
    monkeypatch.delenv("DEBILGI_THOUGHT_PARTS")
    assert await memory.server_hedges(asking) == ()
