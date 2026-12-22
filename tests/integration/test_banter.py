"""Play or attack in the journal (``DEBILGI_THOUGHT_WEIGHT``): irritation with one person, and what
two people's play does and does not teach about a word. Also the guess of a third one's feeling."""

import os
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.cognition import chat_norms, word_weight
from debilgi.cognition.affect import irritation_reading
from debilgi.cognition.word_weight import WordWeights
from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.storage.database import Database

NOW = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)
GUILD, CHANNEL, USER = 1, 10, 100


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "banter.sqlite3", Path("migrations"))
    await database.initialize()
    yield database
    await database.close()


@pytest.fixture(autouse=True)
def flags(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith(("DEBILGI_THOUGHT", "DEBILGI_THINK"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_WEIGHT", "1")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    word_weight._CACHE.clear()
    WordWeights({"тупой": -0.9, "дебил": -0.9, "обидно": -1.0},
                {"тупой": True, "дебил": True}, 9, "t").save(word_weight.weights_path(GUILD))


def ev(n, text, actor=USER, at=NOW):
    return Event(f"e:{n}", GUILD, CHANNEL, actor, None, EventType.MESSAGE_CREATED, at,
                 {"message_id": zlib.crc32(str(n).encode()), "content": text,
                  "author_is_bot": False, "bot_user_id": 7, "bot_mentioned": True}, "discord")


async def said(db, n, text, *, ago, actor=USER):
    at = NOW - ago
    await EventRepository(db).append(ev(f"t{n}", text, actor, at))
    await db.execute(
        "INSERT INTO language_response_traces (trace_id,source_event_id,guild_id,channel_id,"
        "user_id,prompt,status,started_at) VALUES (?,?,?,?,?,?,'withheld',?)",
        (f"tr:{n}", f"e:t{n}", GUILD, CHANNEL, actor, "<@7>" + text, at.isoformat()))


async def reading(db, text):
    return await irritation_reading(db, ev("now", text), text)


def minutes(n):
    return timedelta(minutes=n)


async def test_a_jab_from_a_stranger_is_half_a_blow_until_something_shows_it(db):
    first = await reading(db, "ты тупой")
    assert first.hostile == ("weight:тупой",)
    await said(db, 1, "ты тупой", ago=minutes(1))
    neutral = await reading(db, "пошли в доту")
    laughing = await reading(db, "ахах")
    worse = await reading(db, "ты дебил")
    assert laughing.value == 0.0 < neutral.value <= first.value < worse.value


async def test_a_laughing_jab_is_no_blow_and_after_two_a_plain_one_is_play(db):
    assert (await reading(db, "ты дебил ахах")).value == 0.0
    await said(db, 1, "ты дебил ахах", ago=minutes(9))
    assert (await reading(db, "ты тупой")).hostile  # one laugh is not yet a habit
    await said(db, 2, "ты тупой ахах", ago=minutes(6))
    played = await reading(db, "ты тупой")
    assert played.hostile == () and played.value == 0.0


async def test_play_of_days_ago_still_counts_and_a_hurt_ends_it(db):
    await said(db, 1, "ты дебил ахах", ago=timedelta(days=2))
    await said(db, 2, "ты тупой ахах", ago=timedelta(days=1))
    assert (await reading(db, "ты дебил")).hostile == ()
    await said(db, 3, "ты дебил", ago=minutes(5))
    await said(db, 4, "мне обидно", ago=minutes(4))
    assert (await reading(db, "ты дебил")).hostile == ("weight:дебил",)


async def test_the_play_of_one_person_excuses_no_other(db):
    await said(db, 1, "ты дебил ахах", ago=minutes(9), actor=200)
    await said(db, 2, "ты тупой ахах", ago=minutes(6), actor=200)
    assert (await reading(db, "ты дебил")).hostile


async def test_off_nothing_of_it_is_read(db, monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_WEIGHT")
    assert (await reading(db, "ты тупой")).hostile == ()


# --- what reactions teach about a word ---------------------------------------------------------

async def exchange(db, n, prompt, speaker, answer, reactor):
    for k, (text, actor) in enumerate(((prompt, speaker), (answer, reactor))):
        at = NOW - timedelta(hours=3) + timedelta(minutes=n, seconds=5 * k)
        key = f"x{n}.{k}"
        await EventRepository(db).append(ev(key, text, actor, at))
        await db.execute(
            "INSERT INTO language_discourse_turns (source_id,guild_id,channel_id,message_id,"
            "actor_id,utterance_type,question_status,content,observed_at) VALUES "
            "(?,?,?,?,?,'assertion','not_question',?,?)",
            (f"e:{key}", GUILD, CHANNEL, 10 * n + k, actor, text, at.isoformat()))
    await db.execute(
        "INSERT INTO language_observed_exchanges (answer_event_id,prompt_event_id,guild_id,"
        "channel_id,prompt_act,response_act,prompt_features_json,response_forms_json,"
        "topic_links_json,observed_at) VALUES (?,?,?,?,'q','fragment','[]','[]','[]',?)",
        (f"e:x{n}.1", f"e:x{n}.0", GUILD, CHANNEL, at.isoformat()))


async def test_friends_laughing_off_a_word_do_not_make_it_harmless_from_a_stranger(db):
    for n, (a, b) in enumerate(((1, 2), (2, 1), (3, 4), (4, 3))):
        await exchange(db, n, "ты дебил", a, "сам дебил ахах", b)
    await chat_norms.consolidate(db, GUILD, NOW)
    assert (await chat_norms.load(db, GUILD)).word("дебил") is None
    assert (await reading(db, "ты дебил")).hostile


async def test_a_word_that_hurts_two_people_is_hostile(db):
    await exchange(db, 1, "ты гоблин", 1, "мне обидно", 2)
    await exchange(db, 2, "ты гоблин", 1, "обидно", 3)
    WordWeights({"гоблин": -0.8, "обидно": -1.0}, {"гоблин": True}, 9, "u").save(
        word_weight.weights_path(GUILD))
    await chat_norms.consolidate(db, GUILD, NOW)
    assert (await chat_norms.load(db, GUILD)).word("гоблин").sign == chat_norms.HOSTILE


async def test_the_night_learns_the_servers_signs(db):
    await exchange(db, 1, "привет", 1, "привет", 2)
    learned = await word_weight.rebuild(db, GUILD)
    assert learned.lines == 2 and learned.signs == {}
    assert not word_weight.stale(GUILD) and word_weight.stale(GUILD + 1)


# --- the feeling of a third one ----------------------------------------------------------------

@pytest.mark.parametrize(("asked", "negated"), [
    ("Петя обиделся?", False), ("Пете это понравилось?", True), ("Петя не обиделся?", False),
    ("Петя работает?", None), ("Вася обиделся?", None)])
def test_a_bad_word_told_of_someone_is_guessed_to_be_unpleasant_to_them(
        monkeypatch, asked, negated):
    from types import SimpleNamespace

    from debilgi.language.generative_planner import _felt_on_records
    from debilgi.language.semantic_graph import read_thoughts

    for name in ("LANGUAGE", "CONTENT", "FRAGMENTS", "ROLES", "READING"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    told = read_thoughts("Петя тупой", perspective="user")[0]
    question = read_thoughts(asked, perspective="user")[0]
    felt = _felt_on_records(question, [(SimpleNamespace(), told)], word_weight.for_guild(GUILD))
    assert (felt.negated if felt else None) is negated
    assert felt is None or "guess" in felt.evidence
