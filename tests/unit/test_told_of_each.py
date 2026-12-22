"""Lists, a thing left out beside its quality, words that are a thing and a name, and which one is
asked about."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.events.normalizer import normalize_message_created
from debilgi.events.repository import EventRepository
from debilgi.language.canonical_claims import Known, Unknown, asked_qualities, holds_qualities
from debilgi.language.left_out import with_things
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts
from debilgi.storage.database import Database

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS", "CONTENT",
          "FRAGMENTS", "READING", "WHOLE_LINE", "PARTS")
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _read(line):
    return read_thoughts(line, perspective="other")


def _said(line):
    return [realize_thought(t)[0].text for t in _read(line)]


def _answers(told, asked):
    facts = tuple(t for line in told for r in extract_meanings(line, "e", perspective="other")
                  for t in r.conclusions)
    return [realize_thought(t)[0].text for kind, t in moves_on_records(_read(asked)[0], facts)
            if kind == "answer"]


@pytest.mark.parametrize("line, who", [
    ("Любая химическая формула – это запись.", ("любой", "химический", "формула")),
    ("Всякая хорошая книга учит детей.", ("всякий", "хороший", "книга")),
])
def test_a_word_that_says_which_one_stands_for_no_one(line, who):
    (thought,) = _read(line)
    subject = next(d.argument for d in thought.dependencies if d.role == "subject")
    assert (*(m.lemma for m in subject.modifiers), subject.head.lemma) == who


@pytest.mark.parametrize("line, said", [
    ("Фермер разводит кур, собак и свиней.", [
        "Фермер разводит кур.", "Фермер разводит собак.", "Фермер разводит свиней."]),
    ("Петя, Оля и Вася купили торт.", [
        "Петя купил торт.", "Оля купила торт.", "Вася купил торт."]),
    ("В лесу живут волки, лисы и медведи.", [
        "Волки живут в лесу.", "Лисы живут в лесу.", "Медведи живут в лесу."]),
    ("Озон окисляет также ртуть и серебро.", ["Озон окисляет ртуть.", "Озон окисляет серебро."]),
    ("Мама купила хлеб, а также сыр.", ["Мама купила хлеб.", "Мама купила сыр."]),
])
def test_what_is_told_of_a_list_is_told_of_each(line, said):
    assert _said(line) == said


def test_a_list_is_said_in_the_order_it_was_told_in():
    told = ["Фермер разводит кур, собак и свиней."]
    assert _answers(told, "Кого разводит фермер?") == ["Фермер разводит кур, собак и свиней."]
    assert _answers(told, "Фермер разводит свиней?") == ["Фермер разводит свиней."]


def test_things_found_find_no_one():
    assert not any(d.role == "subject" and d.argument.head.lemma in {"плитка", "ящик"}
                   for t in _read("На складе Козлов нашли 100 ящиков и 5 плиток.")
                   for d in t.dependencies)


@pytest.mark.parametrize("line, whole", [
    ("Белый фосфор ядовит, а красный нетоксичен.",
     "Белый фосфор ядовит, а красный фосфор нетоксичен."),
    ("Белый фосфор ядовит, чёрный и красный нетоксичны.",
     "Белый фосфор ядовит. Чёрный фосфор и красный фосфор нетоксичны."),
    ("Оля любит белый хлеб, а Петя любит чёрный.",
     "Оля любит белый хлеб, а Петя любит чёрный хлеб."),
    ("Белый фосфор ядовит, но полезный.", "Белый фосфор ядовит, но полезный."),
    ("Красный шар большой, а он тяжёлый.", "Красный шар большой, а он тяжёлый."),
    ("Новый телефон дорогой, а старый кот спит.", "Новый телефон дорогой, а старый кот спит."),
])
def test_a_quality_left_alone_gets_its_thing_back(line, whole):
    assert with_things(line) == whole


def test_each_of_the_contrasted_is_kept_apart():
    told = ["Белые медведи живут на севере, а бурые живут в лесу."]
    assert _answers(told, "Где живут бурые медведи?") == ["Бурые медведи живут в лесу."]
    assert _answers(told, "Где живут белые медведи?") == ["Белые медведи живут на севере."]


@pytest.mark.parametrize("line, said", [
    ("Мария Кюри открыла радий.", "Мария Кюри открыла радий."),
    ("Дюма написал роман.", "Дюма написал роман."),
    ("Фермер разводит кур.", "Фермер разводит кур."),
    ("Оля позвала Рому.", "Оля позвала Рому."),
    ("вася позвал колю", "Вася позвал Колю."),
])
def test_a_thing_written_small_is_no_name(line, said):
    assert _said(line) == [said]


def test_a_thing_does_not_do_what_another_gender_did():
    assert not any(d.role == "subject" and d.argument.head.lemma == "роман"
                   for t in _read("Райс написала этот роман.") for d in t.dependencies)


def test_a_sentence_beside_one_that_is_read_is_read_too():
    assert _said("Петя ушёл. Мама и папа купили торт.") == [
        "Петя ушёл.", "Мама купила торт.", "Папа купил торт."]


def test_which_one_is_asked_about():
    asked = asked_qualities("Красный фосфор ядовит?")
    assert asked == (("фосфор", "красный"),)
    assert not holds_qualities(_read("Белый фосфор ядовит.")[0], asked)
    assert holds_qualities(_read("Красный фосфор ядовит.")[0], asked)
    assert holds_qualities(_read("Петя спит.")[0], asked)
    assert asked_qualities("Какой фосфор ядовит?") == asked_qualities("Мой кот спит?") == ()


async def _memory(tmp_path):
    database = Database(tmp_path / "each.sqlite3", MIGRATIONS)
    await database.initialize()
    return database, PropositionMemory(database), EventRepository(database)


def _event(number, content, hour=12, author=3):
    return normalize_message_created(
        message_id=number, guild_id=1, channel_id=2, author_id=author, content=content,
        created_at=datetime(2026, 7, 1, hour, number, tzinfo=UTC), author_is_bot=False,
        bot_user_id=99, bot_mentioned=True)


async def test_what_is_told_again_holds_again(tmp_path):
    database, memory, events = await _memory(tmp_path)
    try:
        for number, hour, author in ((1, 12, 3), (2, 15, 4)):
            await events.append(_event(number, "Озон окисляет ртуть.", hour, author))
            await memory.observe(_event(number, "Озон окисляет ртуть.", hour, author))
        assert isinstance(await memory.retrieve_claims(
            _event(9, "Что окисляет озон?", 15, 4)), Known)
    finally:
        await database.close()


async def test_memory_holds_all_of_a_list_and_answers_only_of_the_one_asked(tmp_path):
    database, memory, events = await _memory(tmp_path)
    try:
        for number, line in enumerate((
                "В лесу живут волки, лисы и медведи.", "Белый фосфор ядовит."), 1):
            await events.append(_event(number, line))
            await memory.observe(_event(number, line))
        rows = await database.fetchall(
            "SELECT subject_ref FROM meaning_claims WHERE predicate = 'жить'")
        assert {r["subject_ref"] for r in rows} == {
            "concept:волк", "concept:лис", "concept:медведь"}
        for number, question, kind in (
                (8, "Красный фосфор ядовит?", Unknown), (9, "Белый фосфор ядовит?", Known)):
            found = await memory.retrieve_claims(_event(number, question))
            assert isinstance(found, kind), question
    finally:
        await database.close()
