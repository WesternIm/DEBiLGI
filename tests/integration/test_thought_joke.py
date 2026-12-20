"""«Шучу» takes back the person's line before (``DEBILGI_THOUGHT_DISPUTE``): the agent reads a
person's «пошутить» about themselves as it reports its own made-up words. Off: as before."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import structured_utterance
from debilgi.language.proposition_memory import PropositionMemory, _takes_back
from debilgi.language.semantic_graph import parse_proposition
from debilgi.storage.database import Database

NOW = datetime(2026, 9, 18, 12, tzinfo=UTC)
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
BOT = 99


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


def _flags(monkeypatch, dispute=True):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "FRAGMENTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")
    if dispute:
        monkeypatch.setenv("DEBILGI_THOUGHT_DISPUTE", "1")
    else:
        monkeypatch.delenv("DEBILGI_THOUGHT_DISPUTE", raising=False)


def turn(event_id, actor, text, seconds):
    return Event(event_id, 1, 2, actor, None, EventType.MESSAGE_CREATED,
                 NOW - timedelta(seconds=seconds), {"content": text, "bot_user_id": BOT}, "test")


async def places(tmp_path, lines):
    database = Database(tmp_path / "joke.sqlite3", MIGRATIONS)
    await database.initialize()
    memory = PropositionMemory(database)
    repository = EventRepository(database)
    for index, (actor, text) in enumerate(lines):
        item = turn(f"e{index}", actor, text, (len(lines) - index) * 10)
        await repository.append(item)
        await memory.observe(item)
    rows = await database.fetchall(
        "SELECT thought_json, speaker_id FROM meaning_claims WHERE predicate = 'жить' "
        "AND (valid_to IS NULL OR valid_to > ?)", (NOW.isoformat(),))
    await database.close()
    return sorted({(r["speaker_id"], d["argument"]["head"]["lemma"])
                  for r in rows for d in json.loads(r["thought_json"])["dependencies"]
                   if d["role"] == "location"})


def test_which_lines_take_back(monkeypatch):
    _flags(monkeypatch)
    for line in ("Шучу", "Да шучу я", "Я пошутил", "Да шучу я, в Москве живу)"):
        assert _takes_back(turn("e", 3, line, 0)), line
    for line in ("Я не шучу", "Я шучу про работу", "Он шутит", "Ты шутишь?", "Я люблю шутить"):
        assert not _takes_back(turn("e", 3, line, 0)), line
    _flags(monkeypatch, dispute=False)
    assert not _takes_back(turn("e", 3, "Шучу", 0))


async def test_a_joke_takes_back_the_line_before(tmp_path, monkeypatch):
    _flags(monkeypatch)
    held = await places(tmp_path, ((3, "Я живу в Москве"), (3, "Я в Бишкеке живу"), (3, "Шучу")))
    assert held == [(3, "москва")]


async def test_only_the_speakers_own_line(tmp_path, monkeypatch):
    _flags(monkeypatch)
    held = await places(tmp_path, ((3, "Я живу в Москве"), (4, "Я живу в Омске"), (4, "Шучу")))
    assert held == [(3, "москва")]


async def test_off_a_joke_changes_nothing(tmp_path, monkeypatch):
    _flags(monkeypatch, dispute=False)
    held = await places(tmp_path, ((3, "Я живу в Москве"), (3, "Я в Бишкеке живу"), (3, "Шучу")))
    assert held == [(3, "бишкек"), (3, "москва")]


async def test_a_question_between_says_nothing(tmp_path, monkeypatch):
    _flags(monkeypatch)
    held = await places(tmp_path, ((3, "Я живу в Москве"), (3, "Нет, я живу в Бишкеке"),
                                   (3, "Где я живу?"), (3, "Да шучу я, в Москве живу)")))
    assert held == [(3, "москва")]



async def test_naming_the_earlier_word_again_goes_back_on_the_change(tmp_path, monkeypatch):
    # «прикалываюсь» is in no list: the person shows what it does by giving «Казань» back
    _flags(monkeypatch)
    lines = [(3, "Я живу в Казани"), (3, "Нет, я живу в Уфе"), (3, "да прикалываюсь, казань)")]
    assert await places(tmp_path, lines) == [(3, "казань")]


async def test_a_walk_in_the_earlier_place_goes_back_on_nothing(tmp_path, monkeypatch):
    _flags(monkeypatch)
    lines = [(3, "Я живу в Казани"), (3, "Нет, я живу в Уфе"), (3, "я в Казани гулял вчера")]
    # Уфа still holds (the correction itself is kept in meaning_supersedes, not here)
    assert (3, "уфа") in await places(tmp_path, lines)


async def test_a_verb_two_people_went_back_with_takes_back_alone(tmp_path, monkeypatch):
    _flags(monkeypatch)
    lines = [(3, "Я живу в Казани"), (3, "Нет, я живу в Уфе"), (3, "да прикалываюсь, казань)"),
             (4, "Я живу в Омске"), (4, "Нет, я живу в Томске"), (4, "прикалываюсь, омск)"),
             (5, "Я живу в Сочи"), (5, "Я живу в Перми"), (5, "Да прикалываюсь")]
    assert await places(tmp_path, lines) == [(3, "казань"), (4, "омск"), (5, "сочи")]


async def test_one_person_s_verb_is_not_learned(tmp_path, monkeypatch):
    _flags(monkeypatch)
    lines = [(3, "Я живу в Казани"), (3, "Нет, я живу в Уфе"), (3, "да прикалываюсь, казань)"),
             (5, "Я живу в Сочи"), (5, "Я живу в Перми"), (5, "Да прикалываюсь")]
    assert (5, "пермь") in await places(tmp_path, lines)
