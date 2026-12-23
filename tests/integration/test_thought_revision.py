"""Memory revised in the order things were told (``DEBILGI_THOUGHT_REVISION``): where the people
of a server keep one thing («живу в …»), the later word takes the earlier one's place; each one's
latest word about a thought is what they hold now, and «думал» is history. Nothing of it rests on
a word list: which places keep one thing is read from what others said. Off: as before."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import held_thoughts as ht
from debilgi.language.proposition_memory import PropositionMemory, _moved_in_held_one
from debilgi.language.semantic_graph import moves_on_records, read_thoughts
from debilgi.storage.database import Database

NOW = datetime(2026, 9, 18, 12, tzinfo=UTC)
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "BELIEFS")
LIVE = frozenset({("жить", "location", "present")})


@pytest.fixture
def base(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_REVISION", raising=False)
    return monkeypatch


@pytest.fixture
def flags(base):
    base.setenv("DEBILGI_THOUGHT_REVISION", "1")
    return base


def read(*lines, perspective="other"):
    return tuple(t for line in lines for t in read_thoughts(line, perspective=perspective))


def one(line, perspective="other"):
    return read_thoughts(line, perspective=perspective)[0]


def said(event_id, actor, text, ago):
    return Event(event_id, 1, 2, actor, None, EventType.MESSAGE_CREATED, NOW - ago,
                 {"content": text}, "test")


OTHERS = (("a1", 11, "Я живу в Казани", timedelta(days=9)),
          ("a2", 12, "Я живу в Томске", timedelta(days=8)),
          ("a3", 12, "Я живу в Томске", timedelta(days=7)),
          ("a4", 13, "Я живу в Перми", timedelta(days=6)),
          ("a5", 13, "Я живу в Перми", timedelta(days=5)))


async def _where_i_live(tmp_path, lines):
    database = Database(tmp_path / "revision.sqlite3", MIGRATIONS)
    await database.initialize()
    try:
        memory = PropositionMemory(database)
        for event_id, actor, text, ago in lines:
            event = said(event_id, actor, text, ago)
            await EventRepository(database).append(event)
            await memory.observe(event)
        found = await memory.retrieve_claims(replace(said("q", 3, "Где я живу?",
                                                          timedelta()), timestamp=NOW))
        return sorted(c.source_event_id for c in getattr(found, "claims", ()))
    finally:
        await database.close()


SPEAKER = (("omsk", 3, "Я живу в Омске", timedelta(minutes=30)),
           ("almaty", 3, "Я теперь живу в Алматы", timedelta(minutes=10)))


async def test_a_new_place_where_people_keep_one_takes_the_old_ones_place(flags, tmp_path):
    assert await _where_i_live(tmp_path, (*OTHERS, *SPEAKER)) == ["almaty"]


async def test_without_others_keeping_one_thing_there_both_stay(flags, tmp_path):
    assert await _where_i_live(tmp_path, SPEAKER) == ["almaty", "omsk"]


async def test_off_both_stay(base, tmp_path):
    assert await _where_i_live(tmp_path, (*OTHERS, *SPEAKER)) == ["almaty", "omsk"]


def test_what_moved_must_be_the_kept_one_place_alone(flags):
    def me(line):
        return one(line, "user")

    assert _moved_in_held_one(me("Я теперь живу в Алматы"), me("Я живу в Омске"), LIVE)
    assert not _moved_in_held_one(me("Я не живу в Алматы"), me("Я живу в Омске"), LIVE)
    assert not _moved_in_held_one(me("Я жил в Алматы"), me("Я живу в Омске"), LIVE)
    assert not _moved_in_held_one(me("Я люблю кошек"), me("Я люблю собак"), LIVE)
    assert not _moved_in_held_one(me("Я теперь живу в Алматы"), me("Я живу в Омске"),
                                  frozenset())


def test_on_records_the_latest_told_stands_where_one_thing_is_kept(flags):
    facts = read("Маша живёт в Лондоне", "Маша теперь живёт в Москве")
    moves = moves_on_records(one("где живёт Маша?"), facts, single=frozenset(
        {("жить", "location")}))
    answers = [m for kind, m in moves if kind == "answer"]
    assert [d.argument.head.lemma for d in answers[0].dependencies
            if d.role == "location"] == ["москва"] and len(answers) == 1
    drinks = moves_on_records(one("что пьёт Маша?"), read("Маша пьёт кофе", "Маша пьёт квас"),
                              single=frozenset({("жить", "location")}))
    # each by itself, or both in one where the parts of a line are read
    assert sorted(d.argument.head.lemma for kind, m in drinks if kind == "answer"
                  for d in m.dependencies if d.role.endswith("direct_object")) == ["квас", "кофе"]


TIMUR = "Тимур врёт"


def test_each_ones_latest_word_on_a_thought_is_what_they_hold(flags):
    told = read("Вася думает, что Тимур врёт", "Вася теперь думает, что Тимур не врёт")
    view = ht.own_view(one(TIMUR), told)
    assert not view.held_for and [h.holder for h in view.held_against] == ["вася"]
    assert [h.content.negated for h in view.before] == [False]
    (held,) = ht.what_holds(one("что думает Вася?"), told)
    assert held.content.negated


def test_what_was_thought_before_is_history(flags):
    view = ht.own_view(one(TIMUR), read("Вася думал, что Тимур врёт"))
    assert not view.held_for and len(view.before) == 1 and view.stance == "unknown"


def test_off_every_word_on_a_thought_counts(base):
    told = read("Вася думает, что Тимур врёт", "Вася теперь думает, что Тимур не врёт")
    view = ht.own_view(one(TIMUR), told)
    assert [h.holder for h in view.held_for] == ["вася"] and not view.before
    assert [h.holder for h in ht.own_view(one(TIMUR), read("Вася думал, что Тимур врёт")
                                         ).held_for] == ["вася"]


def test_a_thought_whose_holder_was_not_read_is_no_fact(base):
    # «больше» is not read yet; what Вася no longer thinks must not become a fact
    assert all(t.clause_kind == "content" or t.predicate.lemma != "врать"
               for t in read("Вася больше не думает, что Тимур врёт"))


def test_a_later_word_told_as_so_stands(flags, base):
    told = read("Тимур врёт", "Тимур не врёт")
    assert ht.own_view(one(TIMUR), told).stance == "known_not"
    base.delenv("DEBILGI_THOUGHT_REVISION")
    assert ht.own_view(one(TIMUR), told).stance == "disputed"
