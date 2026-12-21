"""Н9: in sleep learned values fade toward their base and past feedback is replayed."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.language.arbitration import DEFAULT_WEIGHTS
from debilgi.language.arbitration_repository import ArbitrationRepository
from debilgi.storage.database import Database

NOW = datetime(2026, 7, 20, 3, 0, tzinfo=UTC)


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "sleep.sqlite3",
                  Path(__file__).resolve().parents[2] / "migrations")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


async def test_untrained_profile_is_left_alone(database):
    repository = ArbitrationRepository(database, learning_enabled=True)
    assert await repository.sleep_consolidate(1, NOW) == {"replayed": 0.0, "moved": 0.0}
    assert (await repository.profile(1)).version == 1


async def test_learned_values_fade_and_feedback_is_replayed(database, monkeypatch):
    from tests.integration.test_gain_modulation import _learn

    learned = await _learn(database, monkeypatch, "1")
    repository = ArbitrationRepository(database, learning_enabled=True,
                                       minimum_feedback_observations=1)
    result = await repository.sleep_consolidate(1, NOW, replay_scale=0.0)
    after = await repository.profile(1)
    assert result["moved"] > 0 and result["replayed"] == 1.0
    for name, base in DEFAULT_WEIGHTS.items():
        assert abs(after.weights[name] - base) <= abs(learned.weights[name] - base) + 1e-12
    gains = [k for k in learned.weights if k.startswith("gain:")]
    assert all(abs(after.weights[k]) < abs(learned.weights[k]) for k in gains)
    assert after.observations == learned.observations
