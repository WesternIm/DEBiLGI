"""What a person says of themselves holds as long as people of the server show that place
holds (``DEBILGI_THOUGHT_HOLDING``): until people are seen to change a place, it holds until
the person says otherwise; a place two people changed holds as long as their changes took."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.normalizer import normalize_message_created
from debilgi.events.repository import EventRepository
from debilgi.language.canonical_claims import answer_thought
from debilgi.language.proposition_memory import ClaimQuery, PropositionMemory
from debilgi.storage.database import Database

START = datetime(2026, 11, 14, 12, tzinfo=UTC)


async def _memory(tmp_path):
    database = Database(tmp_path / "holding.sqlite3", Path("migrations"))
    await database.initialize()
    return database, PropositionMemory(database), EventRepository(database)


async def _say(database, memory, events, n, actor, text, at):
    event = normalize_message_created(
        message_id=n, guild_id=1, channel_id=2, author_id=actor, created_at=at, content=text,
        bot_user_id=99, author_is_bot=False)
    await events.append(event)
    await memory.observe(event)
    return event


async def _holds(memory, actor, predicate, at):
    query = ClaimQuery(1, 2, actor, at.isoformat(), "query", predicate)
    return bool(getattr(await memory.query_claims(query), "claims", ()))


@pytest.mark.parametrize("on", [True, False])
async def test_a_place_holds_until_people_show_it_changes(tmp_path, monkeypatch, on):
    for flag in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_INFERENCE"):
        monkeypatch.setenv(flag, "1")
    if on:
        monkeypatch.setenv("DEBILGI_THOUGHT_HOLDING", "1")
    else:
        monkeypatch.delenv("DEBILGI_THOUGHT_HOLDING", raising=False)
    database, memory, events = await _memory(tmp_path)
    try:
        await _say(database, memory, events, 1, 10, "Я живу в Казани", START)
        day_later = START + timedelta(days=1)
        # no one was seen to change where they live: with the flag it holds a day later
        assert await _holds(memory, 10, "жить", day_later) == on
        # two people move from one place to another within two hours
        for n, actor in ((2, 20), (4, 30)):
            await _say(database, memory, events, n, actor, "Я сижу в офисе", START)
            await _say(database, memory, events, n + 1, actor, "Я сижу в кафе",
                       START + timedelta(hours=2))
        await _say(database, memory, events, 9, 10, "Я сижу в офисе", START + timedelta(hours=3))
        assert await _holds(memory, 10, "сидеть", START + timedelta(hours=3, minutes=30))
        # what people change in two hours does not hold for a day; where one lives still does
        assert not await _holds(memory, 10, "сидеть", START + timedelta(days=1))
        assert await _holds(memory, 10, "жить", START + timedelta(days=2)) == on
    finally:
        await database.close()


@pytest.mark.parametrize("on", [True, False])
async def test_what_is_told_of_others_holds_the_same_way(tmp_path, monkeypatch, on):
    """«Химия изучает вещества», «Петя работает врачом»: not gone after an hour; a place people
    change in two hours does not hold for a day, whoever it is told of."""
    for flag in ("LANGUAGE", "INFERENCE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_HOLDING", "1" if on else "0")
    database, memory, events = await _memory(tmp_path)
    try:
        await _say(database, memory, events, 1, 10, "Химия изучает вещества", START)
        await _say(database, memory, events, 2, 10, "Петя работает врачом", START)
        for predicate in ("изучать", "работать"):
            assert await _holds(memory, 10, predicate, START + timedelta(minutes=30))
            assert await _holds(memory, 10, predicate, START + timedelta(days=2)) == on
        for n, actor in ((3, 20), (5, 30)):
            await _say(database, memory, events, n, actor, "Я сижу в офисе", START)
            await _say(database, memory, events, n + 1, actor, "Я сижу в кафе",
                       START + timedelta(hours=2))
        await _say(database, memory, events, 7, 10, "Петя сидит в офисе",
                   START + timedelta(hours=3))
        assert await _holds(memory, 10, "сидеть", START + timedelta(hours=3, minutes=30))
        assert not await _holds(memory, 10, "сидеть", START + timedelta(days=1))
    finally:
        await database.close()


async def test_what_was_told_of_one_person_long_ago_is_a_guess(tmp_path, monkeypatch):
    """«Петя спит», told yesterday: that he still does is said only as a guess; of a kind
    («химия изучает вещества») it stands as told; a later word replaces an earlier one."""
    for flag in ("LANGUAGE", "INFERENCE", "HOLDING", "REVISION", "RULES", "WIDE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    from debilgi.language.semantic_graph import moves_on_records, read_thoughts

    database, memory, events = await _memory(tmp_path)
    try:
        for n, line in enumerate(("Петя спит", "Химия изучает вещества", "Вася живёт в Омске",
                                  "Вася живёт в Туле", "Бот заряжен", "Бот не заряжен")):
            await _say(database, memory, events, n + 1, 10, line, START + timedelta(minutes=n))

        async def told(after):
            query = ClaimQuery(1, 2, 10, (START + after).isoformat(), "")
            known = []
            for verb in ("спать", "изучать", "жить", "быть"):
                found = (await memory.query_claims(replace(query, predicate=verb))).claims
                known += [(c.source_time, answer_thought(c, query)) for c in found]
            return tuple(t for _, t in sorted(known, key=lambda item: item[0]))

        def first(line, facts):
            question, = read_thoughts(line, perspective="user")
            return moves_on_records(question, facts, single=frozenset())[0]

        soon, later = await told(timedelta(minutes=30)), await told(timedelta(days=1))
        assert first("Петя спит?", soon)[0] == "answer"
        assert first("Петя спит?", later)[0] == "guess"
        assert first("Что изучает химия?", later)[0] == "answer"
        kind, thought = first("Где живёт Вася?", later)
        assert kind == "guess"
        assert "тула" in {d.argument.head.lemma for d in thought.dependencies}
        assert [t.negated for t in later if t.predicate.lemma == "быть"] == [True]
    finally:
        await database.close()


async def test_a_guess_of_long_ago_has_its_word_to_be_said_by(tmp_path, monkeypatch):
    """«Лена любит рыбу», told yesterday, was remembered as a guess and could not be said."""
    from debilgi.config import THOUGHT_FLAGS
    from debilgi.language.generative_planner import as_it_stands
    from debilgi.language.planning import ReplyContext
    from debilgi.language.productive_nlg import realize_thought

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    database, memory, events = await _memory(tmp_path)
    try:
        await _say(database, memory, events, 1, 10, "Лена любит рыбу.", START)
        asked = normalize_message_created(
            message_id=2, guild_id=1, channel_id=2, author_id=10, bot_user_id=99,
            created_at=START + timedelta(days=1), content="Кто любит рыбу?", author_is_bot=False)
        found = await memory.retrieve_claims(asked, "Кто любит рыбу?")
        context = as_it_stands(ReplyContext(
            prompt="Кто любит рыбу?", claim_result=found, hedges=(("наверное", 1),)))
        said = answer_thought(context.claim_result.claims[0], found.query)
        assert realize_thought(said)[0].text == "Наверное, Лена любит рыбу."
    finally:
        await database.close()
