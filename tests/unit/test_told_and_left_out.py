"""What one line tells of several, what its second half leaves to the first, and whose word a
thing is (``DEBILGI_THOUGHT_PARTS``). Every line here is made up."""

import pytest

from debilgi.language.canonical_claims import _said_to_asker
from debilgi.language.generative_planner import _as_a_name
from debilgi.language.left_out import with_commas
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
    realize_thought,
)
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "CONTENT", "KNOWLEDGE", "ROLES",
          "FRAGMENTS", "READING", "WHOLE_LINE", "BELIEFS", "CONDITIONS", "SPEECH", "RULES",
          "REVISION", "PARTS")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def read(line):
    return read_thoughts(line, perspective="user")


def said(line):
    """(doing, denied, place → words) of each thought of a line."""
    return [(t.predicate.lemma, t.negated, {
        d.role: " ".join(w.surface for w in (*d.argument.modifiers, d.argument.head))
        for d in t.dependencies}) for t in read(line)]


def answer(told, asked):
    facts = tuple(t for line in ([told] if isinstance(told, str) else told)
                  for r in extract_meanings(line, line, perspective="user") for t in r.conclusions)
    move, thought = moves_on_records(read(asked)[0], facts, single=frozenset())[0]
    return realize_thought(thought)[0].text if move == "answer" else None


@pytest.mark.parametrize(("told", "asked", "either"), [
    ("Бабушка и дед продали дачу", "Кто продал дачу?",
     {"Бабушка и дед продали дачу.", "Дед и бабушка продали дачу."}),
    ("Петя и Оля не пришли", "Кто не пришёл?", {"Петя и Оля не пришли.", "Оля и Петя не пришли."}),
    ("Бабушка и дед продали дачу", "Что продали бабушка и дед?",
     {"Бабушка и дед продали дачу."}),
    ("Бабушка и дед продали дачу", "Дед продал дачу?", {"Дед продал дачу."}),
    (("Петя пьёт кофе", "Петя пьёт квас"), "Что пьёт Петя?",
     {"Петя пьёт кофе и квас.", "Петя пьёт квас и кофе."}),
    # what one of them did is told of that one alone
    ("Дед продал дачу", "Что продали бабушка и дед?", {"Дед продал дачу."}),
])
def test_what_is_told_of_two_is_answered_of_two(told, asked, either):
    assert answer(told, asked) in either


@pytest.mark.parametrize(("told", "asked", "expected"), [
    ("Дима не купил телефон, а Рома купил", "Кто купил телефон?", "Рома купил телефон."),
    ("Дима купил телефон, а Рома нет", "Кто купил телефон?", "Дима купил телефон."),
    ("Дима купил телефон, а Рома нет", "Рома купил телефон?", "Рома не купил телефон."),
    ("Ира уехала, а Толя остался", "Кто остался?", "Толя остался."),
])
def test_the_second_half_borrows_what_it_leaves_out(told, asked, expected):
    assert sorted((answer(told, asked) or "").split()) == sorted(expected.split())


@pytest.mark.parametrize(("line", "put"), [
    ("Света сказала что Игорь уволился", "Света сказала, что Игорь уволился"),
    ("Марат думает что Аня права", "Марат думает, что Аня права"),
    ("Он знает что делать", "Он знает что делать"),
    ("Что купил Игорь", "Что купил Игорь"),
])
def test_a_comma_people_leave_out_is_put_back(line, put):
    assert with_commas(line) == put


@pytest.mark.parametrize("line", ["Марат думает что Аня права", "Света сказала что Игорь ушёл",
                                  "Света сказала, что Игорь ушёл"])
def test_what_someone_holds_is_no_fact(line):
    holds, held = read(line)
    assert holds.predicate.lemma in {"думать", "сказать"} and held.clause_kind == "content"
    assert not any(d.argument.head.lemma == "что" for d in held.dependencies)


@pytest.mark.parametrize(("line", "doing", "places"), [
    ("Все ушли", "уйти", {"subject": "все"}),
    ("Все дети ушли", "уйти", {"subject": "все дети"}),
    ("Каждый получил подарок", "получить", {"subject": "каждый", "direct_object": "подарок"}),
    ("Вася начал курить", "начать", {"subject": "вася", "action_complement": "курить"}),
    ("Суп только начал остывать", "начать",
     {"subject": "суп", "action_complement": "остывать", "manner": "только"}),
    ("Больше всего Петю радует снег", "радовать",
     {"subject": "снег", "direct_object": "петю", "manner": "больше всего"}),
    ("А Костя был прав", "быть", {"subject": "костя", "predicate_complement": "прав"}),
    ("Моего кота зовут Барсик", "называться",
     {"subject": "твой кота", "predicate_complement": "барсик"}),
])
def test_plain_lines_are_read(line, doing, places):
    ((lemma, denied, held),) = said(line)
    assert (lemma, denied) == (doing, False)
    assert {k: v.casefold() for k, v in held.items()} == places


@pytest.mark.parametrize("line", [
    "Все равно ноги не держат",            # «всё равно» is no one
    "Надоело все считать",                 # what is explained, not who
    "Музей только по средам открывается",  # what is limited is not the doing
    "Я сто раз проверила",                 # how often, not what
])
def test_what_may_be_said_otherwise_is_left_alone(line):
    held = [d for _, _, places in said(line) for d in places.items()]
    assert ("manner", "только") not in held
    assert not {("subject", "все"), ("direct_object", "сто")} & set(held)


def test_most_likely_is_a_guess():
    assert all("guess" in t.evidence for t in read("Скорее всего он ушёл"))


@pytest.mark.parametrize(("line", "back"), [
    ("Вася только начал курить", "Вася только начал курить."),
    ("Моего кота зовут Барсик", "Твоего кота зовут Барсик."),
    ("Меня зовут Коля", "Тебя зовут Коля."),
])
def test_it_is_said_back_as_people_say_it(line, back):
    (thought,) = read_thoughts(line, perspective="other")
    assert realize_thought(thought)[0].text.replace("Моего", "Твоего").replace(
        "Меня", "Тебя") == back


def _word(lemma, part="noun", **features):
    return ConceptLexeme(lemma, lemma, part, tuple(features.items()))


def test_the_name_kept_as_one_who_calls_is_told_as_a_name():
    kept = ClauseThought(ConceptLexeme("звать", "зовут", "verb", (("tense", "present"),)), (
        SemanticDependency("subject", ConceptArgument(_word("Коля", animacy="animate"))),
        SemanticDependency("direct_object", ConceptArgument(
            _word("ты", "pronoun", number="singular", person="second")))))
    assert realize_thought(_as_a_name(kept))[0].text == "Тебя зовут Коля."


def test_what_the_asker_calls_their_own_is_theirs():
    mine = ConceptLexeme("мой", "мой", "adjective", participant_ref="discord:user:5")
    kept = ClauseThought(ConceptLexeme("петь", "поёт", "verb"), (SemanticDependency(
        "subject", ConceptArgument(_word("дядя"), (mine,))),))

    def whose(asker):
        return _said_to_asker(kept, asker).dependencies[0].argument.modifiers[0].lemma

    assert whose("discord:user:5") == "твой"
    assert whose("discord:user:6") == "мой"


def test_a_name_in_a_condition_keeps_its_capital():
    (thought,) = read("Нина уйдёт, если Костя придёт")
    assert "Костя" in realize_thought(thought)[0].text


def test_without_the_flag_nothing_of_this_is_done(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_PARTS", "0")
    assert answer("Дима не купил телефон, а Рома купил", "Кто купил телефон?") != (
        "Рома купил телефон.")


def test_a_guess_is_not_kept_as_a_fact(monkeypatch):
    from debilgi.language.semantic_graph import extract_meanings

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    assert extract_meanings("Мой брат спит", "e1")
    assert not extract_meanings("Мой брат, скорее всего, спит", "e2")
    assert not extract_meanings("Наверное, мой брат спит", "e3")
