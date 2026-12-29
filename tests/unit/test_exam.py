"""Everyday talks that no reader was tuned on: counts, prices, ages, reasons, what is left out."""

import re

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.being import cause_of_what_is
from debilgi.language.dialogue_acts import analyze_turn_form
from debilgi.language.left_out import with_doing
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def moves(told, asked):
    facts = tuple(t for line in re.split(r"(?<=\.)\s+", told)
                  for t in read_thoughts(line, perspective="user"))
    question, = read_thoughts(asked, perspective="user")
    return [(kind, realize_thought(t)[0].text) for kind, t in moves_on_records(
        question, facts, single=frozenset()) if t is not None]


def answers(told, asked):
    return [text for kind, text in moves(told, asked) if kind in {"answer", "guess", "conflict"}]


@pytest.mark.parametrize("told, asked, words", [
    # how many there are
    ("У Дани три кота.", "Сколько котов у Дани?", "У Дани три кота."),
    ("На столе две ложки.", "Сколько ложек на столе?", "Две ложки на столе."),
    ("У меня две сестры.", "Сколько у меня сестёр?", "У тебя две сестры."),
    ("У Дани три кота. У Дани два кота.", "Сколько котов у Дани?", "У Дани два кота."),
    ("У Саши нет братьев.", "Сколько братьев у Саши?", "У Саши нет братьев."),
    # who of so many does it, and how many do
    ("Два кота спят на диване.", "Кто спит на диване?", "Два кота спят на диване."),
    ("Два кота спят на диване.", "Сколько котов спит на диване?", "Два кота спят на диване."),
    ("Пять студентов сдали экзамен.", "Кто сдал экзамен?", "Пять студентов сдали экзамен."),
    ("Пришло пять гостей.", "Сколько гостей пришло?", "Пять гостей пришло."),
    # prices and ages
    ("Паша купил велосипед за 90000 тенге.", "За сколько купил велосипед Паша?",
     "Паша купил велосипед за 90000 тенге."),
    ("Билет стоит 5000 тенге.", "Сколько стоит билет?", "Билет стоит 5000 тенге."),
    ("Мне 25 лет.", "Сколько мне лет?", "Тебе 25 лет."),
    ("Мне было 25 лет.", "Сколько мне было лет?", "Тебе было 25 лет."),
    # that a thing is there or not
    ("Дождя не было.", "Был дождь?", "Дождя не было."),
    ("Времени нет.", "Время есть?", "Времени нет."),
    ("Нет, у меня нет машины.", "У меня есть машина?", "У тебя нет машины."),
    ("Окно открыто.", "Окно закрыто?", "Окно открыто."),
    ("Завтра будет тепло.", "Когда будет тепло?", "Завтра будет тепло."),
    # the second of two like clauses says only what is new
    ("Петя любит чай, а Оля кофе.", "Что любит Оля?", "Оля любит кофе."),
    ("Хлеб стоит 200 тенге, а молоко 450.", "Сколько стоит молоко?",
     "Молоко стоит 450 тенге."),
    ("Мне 25 лет, а брату 19.", "Сколько лет брату?", "Брату 19 лет."),
    ("Сын Саши дома.", "Где сын Саши?", "Сын Саши дома."),
    ("Утром было холодно, а днём тепло.", "Когда было тепло?", "Днём было тепло."),
    ("Зимой холодно, а летом жарко.", "Когда жарко?", "Летом жарко."),
    # a yes/no about a number is answered by the number that is so
    ("Нине 40 лет.", "Нине 50 лет?", "Нине 40 лет."),
    ("У Дани три кота.", "У Дани два кота?", "У Дани три кота."),
    # both sides of a line are kept when one of them holds a price
    ("Ерлан купил торт за 5000 тенге, а Айша спит.", "Кто спит?", "Айша спит."),
    ("Ерлан купил торт за 5000 тенге, а Айша цветы за 3000.", "Кто купил торт?",
     "Ерлан купил торт за 5000 тенге."),
    # a count of what was done to; a thing told more fully still answers
    ("Азат выпил три стакана воды.", "Сколько стаканов выпил Азат?",
     "Азат выпил три стакана воды."),
    ("Мой сосед купил две машины.", "Сколько машин купил мой сосед?",
     "Твой сосед купил две машины."),
    ("Петя купил красную машину.", "Кто купил машину?", "Петя купил красную машину."),
    ("Вчера Рустам забыл ключи.", "Когда Рустам забыл ключи?", "Рустам забыл ключи вчера."),
    ("Оля быстро бегает.", "Как Оля бегает?", "Оля бегает быстро."),
    # what one does, is called and fears; when, and because of what
    ("Петя спит.", "Что делает Петя?", "Петя спит."),
    ("Амина спела песню, а Тимур станцевал.", "Что сделал Тимур?", "Тимур станцевал."),
    ("Я Оля.", "Как меня зовут?", "Тебя зовут Оля."),
    ("Зина боится грозы.", "Чего боится Зина?", "Зина боится грозы."),
    ("День рождения Оли в мае.", "Когда день рождения Оли?", "День рождения Оли в мае."),
    ("Рейс отменили из-за тумана.", "Почему отменили рейс?", "Рейс отменили из-за тумана."),
    ("Мы выиграли матч.", "Кто выиграл матч?", "Вы выиграли матч."),
    # comparisons
    ("Река глубже ручья.", "Река глубже, чем ручей?", "Река глубже ручья."),
    ("Поезд быстрее автобуса, но медленнее самолёта.", "Поезд медленнее самолёта?",
     "Поезд медленнее самолёта."),
    ("Айгуль старше Алии.", "Алия старше Айгуль?", "Алия не старше Айгуль."),
])
def test_answered(told, asked, words):
    assert answers(told, asked) == [words]


@pytest.mark.parametrize("told, asked", [
    ("У Дани три кота.", "Сколько собак у Дани?"),
    ("У Дани кот.", "Сколько котов у Дани?"),
    ("У Саши нет братьев.", "Сколько сестёр у Саши?"),
    ("Два кота спят на диване.", "Сколько собак спит на диване?"),
    ("Паша купил велосипед.", "За сколько купил велосипед Паша?"),
    ("Дождя не было.", "Был снег?"),
    ("Кошке 3 года.", "Сколько лет собаке?"),
])
def test_not_made_up(told, asked):
    assert answers(told, asked) == []


def test_slower_than_the_plane_is_not_the_fastest_of_all(monkeypatch):
    told = tuple(read_thoughts("Поезд быстрее автобуса, но медленнее самолёта."))
    asked = read_thoughts("Что быстрее всего?")[0]
    monkeypatch.setenv("DEBILGI_THOUGHT_ASKING", "0")
    assert {kind for kind, _ in moves_on_records(asked, told)} == {"unknown"}
    monkeypatch.setenv("DEBILGI_THOUGHT_ASKING", "1")  # (slower is faster from the other end)
    ((kind, plane),) = moves_on_records(asked, told)
    assert kind == "guess"  # of those that were told of
    assert [d.argument.head.lemma for d in plane.dependencies if d.role == "subject"] == ["самолёт"]


@pytest.mark.parametrize("line, whole", [
    ("Дима живёт в Омске, а Рома в Туле.", "Дима живёт в Омске, а Рома живёт в Туле."),
    ("Петя купил чай, а Оля кофе.", "Петя купил чай, а Оля купила кофе."),
    ("Оля любит кофе, а я чай.", "Оля любит кофе, а я люблю чай."),
    ("Дети ушли в сад, а муж на работу.", "Дети ушли в сад, а муж ушёл на работу."),
    ("Вчера Петя играл в футбол, а Оля в теннис.",
     "Вчера Петя играл в футбол, а вчера Оля играла в теннис."),
    # nothing is left out here, or it is not said what
    ("Петя любит чай, а не кофе.", None),
    ("Живёт в Омске, а работает в Туле.", None),
    ("Петя работает врачом, а Оля учитель.", None),
    ("Петя не любит чай, а Оля кофе.", None),
    ("Ты дурак, а я умный.", None),
    ("Я веду прогноз погоды, а моё любимое время года весна.", None),
])
def test_the_doing_is_put_back(line, whole):
    assert with_doing(line) == (whole or line)


@pytest.mark.parametrize("line, told", [
    ("Петя не выспался, потому что сосед шумел.", ["Петя не выспался.", "Сосед шумел."]),
    ("Мы остались дома, потому что шёл дождь.", ["Мы остались дома.", "Дождь шёл."]),
    ("Петя ушёл не потому, что Оля пришла.", []),
    ("Не уверен, что Оля пришла.", []),
])
def test_a_told_reason_is_told_too(line, told):
    said = [r.text for t in read_thoughts(line, perspective="other")
            for r in realize_thought(t)[:1] if t.clause_kind != "content"]
    assert [s for s in said if s in {"Оля пришла.", *told}] == told


@pytest.mark.parametrize("line, reason", [
    ("Лифт не работает, потому что нет света.", "Света нет."),
    ("Мне холодно, потому что окно открыто.", "Окно открыто."),
    ("Света не пришла, потому что заболела.", "Света заболела."),
])
def test_the_reason_is_kept_as_one(line, reason):
    record = next(r for r in extract_meanings(line, "e") if r.kind == "cause")
    assert realize_thought(record.premises[0])[0].text == reason


def test_the_cause_of_a_state_is_asked_whole():
    cold, = read_thoughts("Мне холодно.", perspective="user")
    assert cause_of_what_is("Почему мне холодно?", cold)
    assert not cause_of_what_is("Почему мне грустно?", cold)
    form = analyze_turn_form("Почему мне холодно?", addressed=True, follows_bot=True,
                             previous_bot_text="Что окно?")
    assert form.kind == "question"
    assert analyze_turn_form("Почему?", addressed=True, follows_bot=True,
                             previous_bot_text="Тебе холодно.").kind == "repair"


def test_a_quality_is_no_name():
    said = realize_thought(read_thoughts("Земля сухая.")[0])[0].text
    assert said == "Земля сухая."


def test_a_number_of_one_thing_says_nothing_of_another():
    assert answers("У Дани три кота.", "У Дани две собаки?") == []


@pytest.mark.parametrize("told, asked", [
    ("Оля быстро бегает.", "Когда Оля бегает?"),
    ("Оля вчера бегала.", "Как Оля бегала?"),
    ("Петя купил машину брата.", "Кто купил машину сестры?"),
    ("Оля купила билеты.", "Сколько билетов купила Оля?"),
    ("Петя любит чай.", "Что делает Петя?"),
    ("Петя не спит.", "Что делает Петя?"),
    ("Петя спал.", "Что делает Петя?"),
    ("Я врач.", "Как меня зовут?"),
])
def test_another_thing_asked_is_not_answered(told, asked):
    assert answers(told, asked) == []


def test_a_whole_question_is_no_repair_of_the_one_before():
    from debilgi.language.dialogue_acts import analyze_turn_form

    form = analyze_turn_form("Что легче бочки?", addressed=True, follows_bot=True,
                             previous_bot_text="Я не знаю, что тяжелее бочки.")
    assert form.kind != "repair"


def test_two_things_are_offered_against_each_other():
    asked = read_thoughts("Что глубже, река или ручей?")
    assert ["alternative" in t.evidence for t in asked] == [True, True]
    said = [d.argument.head.lemma for t in asked for d in t.dependencies if d.role == "subject"]
    assert said == ["река", "ручей"]


@pytest.mark.parametrize("line", [
    "Сегодня холодно, поэтому я надел шапку.",
    "Я надел шапку, потому что холодно.",
])
def test_a_state_told_as_a_reason_is_no_manner_of_the_doing(line):
    told = {t.predicate.lemma: {d.role for d in t.dependencies}
            for t in read_thoughts(line, perspective="user")}
    assert told["надеть"] == {"subject", "direct_object"}
    cause = next(r for r in extract_meanings(line, "e") if r.kind == "cause")
    assert [t.predicate.lemma for t in cause.conclusions] == ["надеть"]
    assert [t.predicate.lemma for t in cause.premises] == ["быть"]


def test_why_a_thing_is_so_asks_by_itself():
    from debilgi.language.dialogue_acts import analyze_turn_form

    form = analyze_turn_form("Почему трава сухая?", addressed=True, follows_bot=True,
                             previous_bot_text="Трава сухая.")
    assert form.kind != "repair"
