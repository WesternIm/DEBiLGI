"""Н5: explicit feedback moves the state gating and the turn-kind expert, never without flag."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.arbitration import (
    ArbitrationProfile,
    ResponseArbitrator,
    ResponseCandidate,
    expert_profile,
)
from debilgi.language.arbitration_repository import ArbitrationRepository
from debilgi.storage.database import Database

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
NOW = datetime(2026, 7, 19, 10, 0, tzinfo=UTC)
AFFECT = {"choice_context": {"affect": {"state_interest": 0.5, "emotion_arousal": -0.2}}}


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "gain.sqlite3", MIGRATIONS)
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


def event(event_id, *, event_type=EventType.MESSAGE_CREATED, payload=None):
    return Event(event_id=event_id, guild_id=1, channel_id=10, actor_id=100, target_id=None,
                 event_type=event_type, timestamp=NOW,
                 payload=payload or {"content": "А футбол любишь?"}, source="test")


async def _learn(database, monkeypatch, flag):
    monkeypatch.setenv("DEBILGI_GAIN_MODULATION", flag)
    prompt = event("discord:message:gain-prompt")
    events = EventRepository(database)
    await events.append(prompt)
    candidates = tuple(
        ResponseCandidate.create(event_id=prompt.event_id, source=source, renderer=renderer,
                                 text=text, speech_act="question", source_confidence=confidence,
                                 metadata=AFFECT)
        for source, renderer, text, confidence in (
            ("dialogue_rule", "relevant", "Футбол мне интересен. А тебе?", 0.9),
            ("graph", "alternative", "Телесериал вышел в 1987 году.", 0.6),
        ))
    profile = ArbitrationProfile.baseline(1)
    if flag == "1":
        profile = expert_profile(profile, "question")
    decision = ResponseArbitrator(minimum_score=0.0).decide(
        event_id=prompt.event_id, prompt="А футбол любишь?", focus_concepts=("футбол",),
        candidates=candidates, recent_replies=(), profile=profile)
    repository = ArbitrationRepository(database, learning_enabled=True,
                                       minimum_feedback_observations=1)
    await repository.save_decision(prompt, decision, mode="active")
    await repository.mark_sent(decision.decision_id, response_message_id=777, sent_at=NOW)
    feedback = event("discord:message:gain-feedback", event_type=EventType.MESSAGE_REPLIED,
                     payload={"content": "да", "reply_to_message_id": 777})
    await events.append(feedback)
    await repository.observe_feedback(feedback)
    return await repository.profile(1)


async def test_feedback_moves_gain_and_expert(database, monkeypatch):
    learned = await _learn(database, monkeypatch, "1")
    gains = {k: v for k, v in learned.weights.items() if k.startswith("gain:")}
    assert gains and all(k.rsplit(":", 1)[1] in {"state_interest", "emotion_arousal"}
                         for k in gains)
    assert learned.weights["act:question:#observations"] == 1.0
    assert any(k.startswith("act:question:") and not k.endswith("#observations")
               for k in learned.weights)
    # the learned modulation is read back: the question expert now differs from the guild
    assert dict(expert_profile(learned, "question").weights) != dict(learned.weights)


async def test_without_flag_nothing_but_the_old_weights(database, monkeypatch):
    learned = await _learn(database, monkeypatch, "0")
    assert not any(k.startswith(("gain:", "act:")) for k in learned.weights)
