"""What the developers told is known apart from what people say, and is believed first."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import taught
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import read_thoughts
from debilgi.storage.database import Database

NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)
KNOWN = """# что знают разработчики
Кит — млекопитающее.
Столица Казахстана — Астана.
Земля не плоская.
Все киты — животные.
"""


@pytest.fixture(autouse=True)
def known(monkeypatch, tmp_path):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv(taught.ENV_DIR, str(tmp_path / "known"))
    (tmp_path / "known").mkdir()
    (tmp_path / "known" / "world.txt").write_text(KNOWN, encoding="utf-8")
    return tmp_path / "known"


def one(line):
    (thought,) = read_thoughts(line, perspective="other")
    return thought


@pytest.mark.parametrize("said, instead", [
    ("Кит — рыба.", "млекопитающее"), ("Земля плоская.", "плоская"),
    ("Столица Казахстана — Алматы.", "астана"),
])
def test_what_goes_against_it_is_seen(said, instead):
    found = taught.against(one(said))
    assert found is not None
    assert instead in {d.argument.head.surface.casefold() for d in found.dependencies}


@pytest.mark.parametrize("said", [
    "Кит — млекопитающее.", "Земля голубая.", "Кит не рыба.", "Лена взяла зонт.", "Кит большой."])
def test_what_is_told_besides_is_no_clash(said):
    assert taught.against(one(said)) is None


def test_a_hundred_people_are_one_line_of_the_list_and_change_nothing(known):
    wrong = one("Кит — рыба.")
    told = [(f"2026-11-{day:02d}", person, wrong) for day in (12, 13) for person in range(100)]
    assert taught.note(1, told, "2026-11-14") == 1
    assert taught.note(1, told, "2026-11-14") == 1  # the same people are no more of them
    line = (known / "clashes.txt").read_text(encoding="utf-8").splitlines()[1]
    assert line == "Кит млекопитающее. | Кит рыба. | 100 | 2 | 2026-11-13"
    assert not taught.stale(1, "2026-11-14") and taught.stale(1, "2026-11-15")
    assert [r.text for r in taught.records()] == KNOWN.splitlines()[1:]  # the list is not read


def test_with_no_files_nothing_is_known(known):
    (known / "world.txt").unlink()
    assert taught.records() == () and taught.bearing_on(one("Кит — рыба.")) == ()
    assert not taught.stale(1, "2026-11-15")


async def test_what_people_told_is_held_against_it_at_night(known, tmp_path):
    database = Database(tmp_path / "taught.sqlite3", Path("migrations"))
    await database.initialize()
    try:
        memory = PropositionMemory(database, timezone=ZoneInfo("Asia/Almaty"))
        lines = ["Кит — рыба.", "Кит — рыба.", "Я разраб, это из данных: кит — рыба.",
                 "Лена купила зонт."]
        for n, line in enumerate(lines):
            event = Event(f"discord:message:{n}", 1, 2, 90 + n, None, EventType.MESSAGE_CREATED,
                          NOW + timedelta(minutes=n), {"content": line}, "test")
            await EventRepository(database).append(event)
            await memory.observe(event)
        assert await taught.compare(database, 1, "2026-11-15") == 1
    finally:
        await database.close()
    assert "рыба. | 2 | 1 |" in (known / "clashes.txt").read_text(encoding="utf-8")
    assert all(r.source_event_id.startswith("known:") for r in taught.records())
