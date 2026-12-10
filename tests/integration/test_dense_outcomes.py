"""Stage Н1: a person's next message is the reaction to the agent's turn (flag only).

``DEBILGI_DENSE_OUTCOMES=1`` lets a link-less message close the agent's latest turn to that
person as a consequence, so the person forecast learns from ordinary talk and not only from
Discord replies and emoji. Such a reading is a reaction only: it never carries reward.
"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.experience.meaning_intents import NEAREST_TURN_WINDOW, MeaningIntentRepository
from debilgi.language.communication import MessagePlan, ReaderGoal
from debilgi.language.generative_planner import DerivedPlan, DialogueObjective
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme
from debilgi.language.productive_nlg import SemanticDependency as Dependency
from debilgi.storage.database import Database

NOW = datetime(2026, 12, 10, 12, tzinfo=UTC)
OBJECTIVE = DialogueObjective("respond", None, None, (), ())
GOAL = ReaderGoal("respond", None, (), None, False)
USER, OTHER, BOT = 100, 200, 7


@pytest.fixture
async def database(tmp_path):
    db = Database(tmp_path / "dense.sqlite3", Path(__file__).resolve().parents[2] / "migrations")
    await db.initialize()
    yield db
    await db.close()


@pytest.fixture
def dense(monkeypatch):
    monkeypatch.setenv("DEBILGI_DENSE_OUTCOMES", "1")


def message(name, seconds, text, *, user=USER, **payload):
    return Event(name, 1, 10, user, None, EventType.MESSAGE_CREATED,
                 NOW + timedelta(seconds=seconds),
                 {"content": text, "author_is_bot": False, "bot_user_id": BOT, **payload}, "test")


def proposal():
    claim = ClauseThought(
        ConceptLexeme("читать", "читать", "verb", (("tense", "present"),)),
        (Dependency("subject", ConceptArgument(ConceptLexeme("маша", "Маша", "noun"))),),
        confidence=0.9,
    )
    return DerivedPlan(MessagePlan(GOAL, claim), "continue_from_memory", ())


async def turn(db, repo, name, seconds, *, user=USER, response_id=1000):
    """The agent answers `user` at NOW+seconds+1 with Discord message `response_id`."""
    prompt = message(name, seconds, "Маша читает.", user=user)
    await EventRepository(db).append(prompt)
    selected = await repo.choose(prompt, (proposal(),), OBJECTIVE, parent_intent_id="parent")
    assert selected is not None
    assert await repo.record_sent(prompt, intention_id=selected.intention_id,
                                  response_message_id=response_id,
                                  created_at=prompt.utc_timestamp + timedelta(seconds=1))
    return selected.intention_id


async def say(db, repo, event):
    await EventRepository(db).append(event)
    return await repo.observe(event)


async def consequences(db):
    return [dict(row) for row in await db.fetchall(
        "SELECT intention_id, event_id, outcome_type, external_value"
        " FROM language_meaning_consequences ORDER BY observed_at")]


async def test_without_the_flag_a_linkless_message_closes_nothing(database, monkeypatch):
    monkeypatch.setenv("DEBILGI_DENSE_OUTCOMES", "0")
    repo = MeaningIntentRepository(database, exploration_rate=0)
    await turn(database, repo, "p", 0)
    assert not await say(database, repo, message("next", 5, "понятно"))
    assert await consequences(database) == []


async def test_the_next_message_is_the_reaction_but_never_a_reward(database, dense):
    repo = MeaningIntentRepository(database, exploration_rate=0)
    intention = await turn(database, repo, "p", 0)
    # an explicit word of rejection, but no reply link: a reaction is read, no reward is given
    assert not await say(database, repo, message("next", 5, "Неправильно."))
    [row] = await consequences(database)
    assert row == {"intention_id": intention, "event_id": "next",
                   "outcome_type": "explicit_rejection", "external_value": None}
    status = await database.fetchone(
        "SELECT status, reward FROM language_meaning_intentions WHERE intention_id=?",
        (intention,))
    assert (status["status"], status["reward"]) == ("sent", None)


async def test_only_the_first_message_after_the_turn_is_read(database, dense):
    repo = MeaningIntentRepository(database, exploration_rate=0)
    await turn(database, repo, "p", 0)
    await say(database, repo, message("first", 5, "понятно"))
    await say(database, repo, message("second", 9, "а ещё что"))
    assert [row["event_id"] for row in await consequences(database)] == ["first"]


async def test_a_message_that_is_not_an_answer_to_the_turn_is_left_alone(database, dense):
    repo = MeaningIntentRepository(database, exploration_rate=0)
    await turn(database, repo, "p", 0)
    # another person speaks: the turn was not theirs
    await say(database, repo, message("other", 3, "привет", user=OTHER))
    # the person names someone else
    await say(database, repo, message("named", 4, "ты видел?", mentioned_user_ids=[OTHER]))
    assert await consequences(database) == []
    # the person replies to some other message: the link names its own target
    await say(database, repo, replace(message("linked", 5, "да"),
                                      event_type=EventType.MESSAGE_REPLIED,
                                      payload={"content": "да", "reply_to_message_id": 55}))
    assert await consequences(database) == []


async def test_a_late_message_or_a_later_turn_to_someone_else_is_not_read(database, dense):
    repo = MeaningIntentRepository(database, exploration_rate=0)
    await turn(database, repo, "p", 0)
    late = NEAREST_TURN_WINDOW.total_seconds() + 5
    await say(database, repo, message("late", late, "понятно"))
    assert await consequences(database) == []
    # a fresh turn to USER, then a turn to OTHER: USER's message answers neither
    await turn(database, repo, "p2", late + 10, response_id=1001)
    await turn(database, repo, "p3", late + 12, user=OTHER, response_id=1002)
    await say(database, repo, message("after", late + 20, "понятно"))
    assert await consequences(database) == []


async def test_the_person_forecast_learns_from_ordinary_talk(database, dense, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    repo = MeaningIntentRepository(database, exploration_rate=0)
    for n in range(2):
        start = n * 60
        await turn(database, repo, f"p{n}", start, response_id=1000 + n)
        await say(database, repo, message(f"laugh{n}", start + 5, "ахахах"))
    forecast = await repo.person_forecast(message("now", 200, "?"))
    assert forecast["serious"]["checks"] == 2 and forecast["serious"]["top"] == "laughed"
    for table in ("meaning_claims", "meaning_evidence", "meaning_support"):
        assert (await database.fetchone(f"SELECT COUNT(*) FROM {table}"))[0] == 0


def test_move_families_names_what_the_choice_never_got() -> None:
    """(Н2 diagnostic) kinds of move that reach the choice are offered; the rest are missing."""
    from types import SimpleNamespace

    from debilgi.experience.meaning_intents import move_families

    def proposal(operation: str, kind: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(operation=operation,
                               plan=SimpleNamespace(hypothesis={"kind": kind} if kind else {}))

    one = move_families((proposal("answer"),), "free_form")
    assert one["count"] == 1 and not one["choice_possible"]
    assert one["offered"] == ["serious"]
    assert one["missing"] == ["counter", "reaction", "play", "stance"]

    two = move_families((proposal("answer"), proposal("opinion")), "free_form")
    assert two["choice_possible"] and two["offered"] == ["serious", "stance"]
    assert two["mode"] == "free_form"
    assert move_families((), None) == {"count": 0, "offered": [], "mode": None,
                                       "missing": list(("serious", "counter", "reaction",
                                                        "play", "stance")),
                                       "choice_possible": False}
