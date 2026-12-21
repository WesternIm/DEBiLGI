"""The night on a silent line (``DEBILGI_THOUGHT_NIGHT``): same-shape lines, no echo guesses."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.config import Settings
from debilgi.discord.bot import create_bot
from debilgi.events.models import Event, EventType
from debilgi.events.normalizer import normalize_message_created
from debilgi.events.repository import EventRepository
from debilgi.language.response_trace import ResponseTraceRepository
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 21, 10, tzinfo=UTC)
TALK = (("Петя встретил Васю.", 31), ("Ого, круто!", 32), ("Дима заболел.", 33),
        ("Блин, жаль.", 34), ("Коля встретил Аню.", 32), ("Ну круто.", 31))


# the thinking the night works with: the flags the agent runs with when it thinks in records
THINKING = (
    "DEBILGI_THOUGHT_LANGUAGE",
    "DEBILGI_THOUGHT_INFERENCE",
    "DEBILGI_THOUGHT_WIDE",
    "DEBILGI_THOUGHT_ANSWER",
    "DEBILGI_THOUGHT_FRAGMENTS",
    "DEBILGI_THOUGHT_RULES",
    "DEBILGI_THOUGHT_DISPUTE",
    "DEBILGI_THOUGHT_CONTENT",
    "DEBILGI_THOUGHT_IMAGE",
    "DEBILGI_THOUGHT_DISTRIBUTIONAL",
    "DEBILGI_THINKING",
    "DEBILGI_THINKING_GENERALIZE",
    "DEBILGI_DENSE_OUTCOMES",
    "DEBILGI_GAIN_MODULATION",
    "DEBILGI_SLEEP_REPLAY",
    "DEBILGI_LATE_INHIBITION",
    "DEBILGI_ATTENTION",
    "DEBILGI_HABITUATION",
    "DEBILGI_EXPECTED_UTILITY",
    "DEBILGI_ALTERNATIVES",
    "DEBILGI_THOUGHT_ISLANDS",
    "DEBILGI_THOUGHT_HOLDING",
    "DEBILGI_THOUGHT_SAME_LINE",
    "DEBILGI_THOUGHT_ROLES",
    "DEBILGI_THOUGHT_KNOWLEDGE",
    "DEBILGI_THOUGHT_CONCEPTS",
    "DEBILGI_THOUGHT_SELF",
    "DEBILGI_THOUGHT_SURPRISE",
    "DEBILGI_THOUGHT_SATIATION",
    "DEBILGI_THOUGHT_SENSES",
    "DEBILGI_THOUGHT_BELIEFS",
)


@pytest.fixture
async def bot(tmp_path, monkeypatch):
    for name in THINKING:
        monkeypatch.setenv(name, "1")
    database = Database(tmp_path / "night.sqlite3", Path("migrations"))
    await database.initialize()
    settings = Settings(discord_token=None, database_path=database.path,
                        migrations_path=Path("migrations"), test_replies_enabled=True)
    agent = create_bot(settings, database, EventRepository(database))
    await agent.pipeline.start()
    previous = None
    for n, (text, actor) in enumerate(TALK):
        item = normalize_message_created(
            message_id=500 + n, guild_id=1, channel_id=2, author_id=actor,
            created_at=NOW - timedelta(minutes=30 - n), content=text, author_is_bot=False,
            reply_to_message_id=previous, reply_to_author_id=None, bot_user_id=9)
        await agent.pipeline.publish(item)
        await agent.pipeline.join()
        previous = 500 + n if n % 2 == 0 else None
    yield agent, database
    await agent.close()
    await database.close()


async def hole(db, text, n=1):
    target = Event(f"night:{n}", 1, 2, 35, 9, EventType.MESSAGE_CREATED, NOW,
                   {"message_id": 900 + n, "bot_user_id": 9, "bot_mentioned": True,
                    "content": text, "author_is_bot": False}, "discord")
    await EventRepository(db).append(target)
    trace = ResponseTraceRepository(db)
    await trace.begin(target, prompt=text)
    await trace.finish(target.event_id, status="withheld", final_text=None)
    return target


async def test_lines_of_the_same_shape_and_feeling(bot, monkeypatch):
    agent, db = bot
    learning = agent.reply_service._semantic_assimilation.dialogue_learning
    target = await hole(db, "Маша встретила Олю.")
    monkeypatch.delenv("DEBILGI_THOUGHT_NIGHT", raising=False)
    assert await learning.same_shape_lines(target, "Маша встретила Олю.") == ()
    monkeypatch.setenv("DEBILGI_THOUGHT_NIGHT", "1")
    lines = await learning.same_shape_lines(target, "Маша встретила Олю.")
    assert set(lines) == {"Петя встретил Васю.", "Коля встретил Аню."}


async def test_a_statement_is_not_guessed_back_at_night(bot, monkeypatch):
    agent, db = bot
    target = await hole(db, "Маша встретила Олю.")
    monkeypatch.setenv("DEBILGI_THOUGHT_NIGHT", "1")
    after = [c["text"] for c in await agent.reply_service.replay_sleep_episode(target)]
    assert not any(t.startswith(("Наверное", "Возможно")) for t in after)
    assert not any("не знаю ответа" in t.casefold() for t in after)


async def test_a_question_still_gets_its_night_guess(bot, monkeypatch):
    from debilgi.language.dialogue_learning import line_asks

    monkeypatch.setenv("DEBILGI_THOUGHT_NIGHT", "1")
    assert line_asks("Ты хочешь плавать?")
    assert not line_asks("Маша встретила Олю.")
