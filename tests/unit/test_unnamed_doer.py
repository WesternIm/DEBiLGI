"""Who did it is never made up: a doing takes the doer of the clause before only when its form
allows it, and one of several with no one named stays unnamed («Матч отменили»)."""

import pytest

from debilgi.cognition.dialogue_tasks import _requested_utterance
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import (
    extract_meanings,
    moves_on_records,
    read_thoughts,
    unnamed_doer,
)
from debilgi.language.structured_utterance import analyze_structured_utterance


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "CONTENT", "KNOWLEDGE", "ROLES",
                 "FRAGMENTS", "READING", "WHOLE_LINE", "BELIEFS", "CONDITIONS", "PARTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def kept(line):
    return [t for r in extract_meanings(line, "e") for t in (*r.premises, *r.conclusions)]


def doer(thought):
    who = next(d.argument for d in thought.dependencies if d.role == "subject")
    return None if unnamed_doer(who) else who.head.lemma


@pytest.mark.parametrize(("line", "doing", "who"), [
    ("Если пойдёт дождь, матч отменят", "отменить", None),
    ("Если Егор заболеет, матч отменят", "отменить", None),
    ("Если дети заболеют, матч отменят", "отменить", None),
    ("Лена купила билет, но концерт отменили", "отменить", None),
    ("Петя уехал, а дом продали", "продать", None),
    ("Если я заболею, меня уволят", "уволить", None),
    ("Если Петя заболеет, пойду домой", "пойти", "ты"),
    ("Если Петя придёт, купит хлеб", "купить", "петя"),
    ("Дети пришли и съели торт", "съесть", "ребёнок"),
    ("Вася пришёл домой. Читает книгу.", "читать", "вася"),
    ("Когда Аня вернётся, позвонит маме", "позвонить", "аня"),
    ("Удаляет элемент из списка.", "удалять", None),
    ("Соседи хвалят этот двор и не чистят его", "чистить", "сосед"),
])
def test_a_doer_is_borrowed_only_where_the_form_allows(line, doing, who):
    assert {doer(t) for t in kept(line) if t.predicate.lemma == doing} == {who}


@pytest.mark.parametrize("line", [
    "Спешат те, кто опоздал", "Зачем вы, Оля, спросили меня о доме?"])
def test_no_one_is_left_unnamed_where_the_line_names_them(line):
    assert not [t for t in read_thoughts(line, perspective="user") if doer(t) is None]


def test_how_it_is_around_is_said_of_no_one():
    assert not [t for t in kept("Если Петя придёт, будет весело") if t.predicate.lemma == "быть"]


@pytest.mark.parametrize(("told", "asked", "answer"), [
    ("Матч отменили", "Матч отменили?", "Матч отменили."),
    ("Матч отменили", "Что отменили?", "Матч отменили."),
    ("Матч отменили", "Кто отменил матч?", None),
    ("Матч отменили", "Егор отменил матч?", None),
    ("Если пойдёт дождь, матч отменят", "Матч отменят?", "Матч отменят, если пойдёт дождь."),
    ("Если пойдёт дождь, матч отменят", "Дождь отменит матч?", None),
    ("Пете подарили часы", "Кому подарили часы?", "Пете подарили часы."),
    ("Меня уволили", "Кого уволили?", "Тебя уволили."),
    ("Остался только Витя", "Кто остался?", "Только Витя остался."),
    ("Остался только Витя", "Витя остался?", "Витя остался."),
    ("Остался только Витя", "Петя остался?", None),
])
def test_what_was_told_answers_and_nothing_more(told, asked, answer):
    question, = read_thoughts(asked, perspective="user")
    kind, thought = moves_on_records(question, read_thoughts(told, perspective="user"))[0]
    if answer is None:
        assert kind == "unknown"
    else:
        assert (kind, realize_thought(thought)[0].text) == ("answer", answer)


@pytest.mark.parametrize(("line", "does"), [
    ("Если лодка тяжёлая, на неё не действует никаких волн", False),
    ("Если Петя уедет, у него не будет денег", False),
    ("Если Петя придёт, не купит у них хлеба", True),
    ("Петя пришёл к Коле и не взял у него денег", True),
])
def test_what_is_not_there_is_not_done_by_the_one_spoken_of(line, does):
    assert any(t.negated for t in kept(line)) is does


def test_what_was_said_is_no_request_to_say_it():
    def asked(line, predicate):
        structure = analyze_structured_utterance(line)
        return _requested_utterance(structure, structure.clauses[0], predicate)

    assert asked("кто сказал правду?", "сказать") is None
    assert asked("скажи привет", "сказать") == "привет"


@pytest.mark.parametrize(("line", "done_to"), [
    ("Удаляет элемент из списка.", "элемент"),
    ("Возвращает число элементов в массиве.", "число"),
    ("Вставляет строку в указанную позицию.", "строка"),
])
def test_one_who_is_not_named_does_it_to_the_thing_named(line, done_to):
    thought, = read_thoughts(line, perspective="user")
    assert doer(thought) is None
    assert [d.argument.head.lemma for d in thought.dependencies
            if d.role == "direct_object"] == [done_to]
