"""What only tells which thing is meant is folded away and put back word for word."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from debilgi.events.normalizer import normalize_message_created
from debilgi.events.pipeline import EventPipeline
from debilgi.events.repository import EventRepository
from debilgi.language.line_core import folded, unknown_names
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts
from debilgi.language.structured_utterance import analyze_structured_utterance
from debilgi.storage.database import Database

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS", "CONTENT",
          "FRAGMENTS", "READING", "WHOLE_LINE", "PARTS")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in [n for n in os.environ if n.startswith("DEBILGI_THOUGHT")]:
        monkeypatch.delenv(name)
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _read(line):
    return read_thoughts(line, perspective="other")


def _said(line):
    return [realize_thought(t)[0].text.replace(" это ", " ") for t in _read(line)]


def _roles(line):
    return [{d.role: d.argument.head.surface.casefold() for d in t.dependencies}
            for t in _read(line)]


def _answers(told, asked):
    facts = tuple(t for line in told for r in extract_meanings(line, "e", perspective="other")
                  for t in r.conclusions)
    return [realize_thought(t)[0].text.replace(" это ", " ")
            for kind, t in moves_on_records(_read(asked)[0], facts) if kind != "step"]


def test_a_line_is_folded_to_its_heart():
    line = "Катализатор — это вещество, которое ускоряет реакцию."
    short, after, before = folded(line, analyze_structured_utterance(line))
    assert short == "Катализатор — это вещество."
    assert [(m.word, m.text) for m in after] == [("вещество", ", которое ускоряет реакцию")]
    assert before == ()


@pytest.mark.parametrize("line, said", [
    ("Катализатор — это вещество, которое ускоряет реакцию.",
     "Катализатор вещество, которое ускоряет реакцию."),
    ("Металлы — это простые вещества.", "Металлы простые вещества."),
    ("Скорость роста клеток повышает температуру.",
     "Скорость роста клеток повышает температуру."),
    ("Большинство людей любят чай.", "Большинство людей любит чай."),
    ("Дом построен из старого кирпича.", "Дом построен из старого кирпича."),
    ("Вода обладает рядом свойств.", "Вода обладает рядом свойств."),
    ("Врач лечит двух больших птиц.", "Врач лечит двух больших птиц."),
    ("Оля купила два больших торта.", "Оля купила два больших торта."),
    ("Сёла могли стоять на разных ступенях каменной лестницы.",
     "Сёла могли стоять на разных ступенях каменной лестницы."),
    ("Экзотермические реакции — это реакции с выделением энергии.",
     "Экзотермические реакции реакции с выделением энергии."),
])
def test_the_pieces_go_back_where_they_stood(line, said):
    assert _said(line) == [said]


def test_a_name_no_dictionary_holds_does_the_doing():
    assert _roles("Лавуазье получал водород.") == [
        {"subject": "лавуазье", "direct_object": "водород"}]
    # one form for the doer and for what it is done to, both of them: nothing tells which
    assert _roles("Водород получал Лавуазье.") == []


def test_an_unknown_word_with_no_capital_is_not_made_a_thing():
    assert _roles("лавуазье получал водород.") == []


def test_an_unknown_name_is_looked_for_past_the_opening_word_only():
    def names(line):
        return list(unknown_names(line, analyze_structured_utterance(line)).values())

    assert names("Водород получал Лавуазье.") == ["Лавуазье"]
    assert names("Устали. Проорали свой матч.") == []


@pytest.mark.parametrize("line", [
    "Генри Кавендиш открыл водород.", "Водород открыл Генри Кавендиш.",
    "Водород открыл Генри Кавендиш (1731-1810)."])
def test_a_first_name_of_one_form_goes_by_the_surname(line):
    assert _roles(line) == [{"subject": "кавендиш", "direct_object": "водород"}]
    assert _said(line)[0].startswith("Генри Кавендиш")


@pytest.mark.parametrize("line, two", [
    ("Кислоты состоят из водорода H+ и кислотного остатка A—.", ["водорода", "остатка"]),
    ("Оля говорила про маму и старшую сестру.", ["маму", "сестру"]),
    ("Дом построен из камня и старого кирпича.", ["камня", "кирпича"]),
])
def test_both_of_two_things_are_kept(line, two):
    assert [d.argument.head.surface for t in _read(line) for d in t.dependencies
            if d.argument.preposition] == two


@pytest.mark.parametrize("line", [
    "Соседи котят любят.",               # the kittens may be what is loved
    "А потом скажут рука соседа.",       # no hand says it
    "Совет усилит доверие друг к другу и врача.",
])
def test_nothing_is_made_up_from_a_fold(line):
    assert not any(r.get("subject") in {"соседи", "рука", "друг"} for r in _roles(line))


@pytest.mark.parametrize("line, said", [
    ("Меньше снижается радиус.", "Радиус снижается меньше."),  # no small radius
    ("Раньше Петя жил в Туле.", "Петя жил раньше в Туле."),
])
def test_a_comparative_tells_of_the_doing(line, said):
    assert _said(line) == [said]
    stored = [t for r in extract_meanings(line, "e", perspective="other") for t in r.conclusions]
    assert [realize_thought(t)[0].text for t in stored] == [said]


def test_neither_of_two_is_the_other():
    assert all("predicate_complement" not in r for r in _roles("Будет перерыв и реклама."))


@pytest.mark.parametrize("line, roles", [
    ("Большую известность имеет озеро.", {"subject": "озеро", "direct_object": "известность"}),
    ("Наши старые качели чинились в сарае.", {"subject": "качели", "location": "сарае"}),
    ("Зимой дворы начали с большим трудом убирать старые дорожки.",
     {"subject": "дворы", "action_complement": "убирать"}),
    ("Кошка нашла повод выйти на улицу.", {"subject": "кошка", "direct_object": "повод"}),
])
def test_the_one_named_does_it(line, roles):
    assert any(roles.items() <= r.items() for r in _roles(line))


def test_no_one_unnamed_does_what_someone_named_does():
    assert all(r["subject"] for r in _roles("Эту песню поют и наши соседи."))


def test_since_a_year_is_a_time():
    assert _roles("Запрет действует в Туле с 1978 г.")[0]["time"] == "с 1978 г"


async def test_memory_holds_what_was_read(tmp_path):
    database = Database(tmp_path / "m.sqlite3", Path(__file__).parents[2] / "migrations")
    await database.initialize()
    pipeline = EventPipeline(EventRepository(database), (PropositionMemory(database).observe,))
    await pipeline.start()
    try:
        for n, line in enumerate(("Лавуазье получал водород.", "Меньше снижается радиус.")):
            await pipeline.publish(normalize_message_created(
                message_id=100 + n, guild_id=1, channel_id=2, author_id=11,
                created_at=datetime(2026, 11, 14, tzinfo=UTC), content=line,
                author_is_bot=False, bot_user_id=22, bot_mentioned=True))
        await pipeline.join()
        kept = [r["thought_json"] for r in await database.fetchall(
            "SELECT thought_json FROM meaning_claims")]
        assert len(kept) == 2
        assert any('"лавуазье"' in k and '"водород"' in k for k in kept)
        assert not any('"маленький"' in k for k in kept)
    finally:
        await pipeline.stop()
        await database.close()


def test_the_whole_piece_is_answered():
    told = ["Катализатор — это вещество, которое ускоряет реакцию.", "Лавуазье получал водород.",
            "Водород открыл Генри Кавендиш."]
    assert _answers(told, "Кто получал водород?") == ["Лавуазье получал водород."]
    assert _answers(told, "Кто открыл водород?") == ["Генри Кавендиш открыл водород."]
    assert _answers(told, "Что такое катализатор?") == [
        "Катализатор вещество, которое ускоряет реакцию."]


def test_without_the_flag_nothing_is_folded(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_PARTS")
    assert _read("Катализатор — это вещество, которое ускоряет реакцию.") == () or all(
        m.part_of_speech != "mark" for t in _read("Катализатор — это вещество, которое ускоряет "
                                                  "реакцию.")
        for d in t.dependencies for m in d.argument.postmodifiers)
