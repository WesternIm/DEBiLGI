"""Reckoning by heaps (``DEBILGI_THOUGHT_NUMBERS``): the ways are made of «one more» and «one
less», signs and words get their meaning from lessons, and what was not heard is not reckoned."""

from collections import Counter
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.reckoning import asked, written
from debilgi.reckoning.heaps import WAYS, find, laws
from debilgi.reckoning.signs import NotKnown, Signs
from debilgi.reckoning.stories import CannotBe, NotTold, Stories

LESSONS = Path(__file__).parents[2] / "scripts" / "offline" / "lessons"
SIGNS = ("2 + 3 = 5", "7 - 2 = 5", "6 - 5 = 1", "2 * 3 = 6", "8 / 2 = 4", "4 * 2 = 8",
         "9 / 3 = 3", "2 + 3 * 2 = 8", "9 - 2 * 3 = 3", "9 - 3 + 2 = 8")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv(asked.ENV_LESSON, raising=False)
    from debilgi.language import heard_forms

    heard_forms._loaded.cache_clear()  # (what was read of it with other switches is not kept)


def rows(name):
    return [line.split("|") for line in (LESSONS / name).read_text(encoding="utf-8").splitlines()
            if line.strip() and line[0] not in "#@"]


def solve(stories, story, question):
    told = asked.told_in(story, question, asked.lesson().numbers)
    if told is None:
        return "?"
    try:
        return str(stories.answer(*told))
    except NotTold:
        return "?"
    except CannotBe:
        return "!"


def read(line):
    from debilgi.language.semantic_graph import read_thoughts

    return read_thoughts(line, perspective="other")


# --- heaps and signs ---------------------------------------------------------------------------

def test_the_four_ways_are_made_of_one_more_and_one_less():
    done = {(w(6, 3), w(2, 5)) for w in WAYS}
    assert {(9, 7), (3, None), (18, 10), (2, None)} <= done


def test_a_dependence_is_found_and_a_law_that_misses_once_is_thrown_out():
    tree = find([({"a": 2, "b": 3}, 6), ({"a": 4, "b": 2}, 8), ({"a": 5, "b": 3}, 15)], 2)
    assert tree({"a": 12, "b": 30}) == 360
    held, missed = laws()
    assert held and missed


@pytest.mark.parametrize("line, number", [
    ("5 - 2", 3), ("x + 2 = 5", 3), ("7 * x + 5 = 75", 10), ("(2 + 3) * 4", 20),
    ("100 - 30 - 20", 50), ("x + x = 10", 5), ("2 - 5", None), ("7 / 2", None)])
def test_signs_mean_what_the_lesson_shows(line, number):
    assert Signs.learn(SIGNS).reckon(line) == number


def test_another_notation_is_learnt_the_same_way():
    other = Signs.learn(["3 @ 4 ~ 7", "2 @ 2 ~ 4", "5 # 2 ~ 3"])
    assert other.same == "~" and other.reckon("40 @ x ~ 100") == 60


def test_an_order_the_lesson_did_not_settle_is_not_known():
    with pytest.raises(NotKnown):
        Signs.learn(SIGNS).reckon("2 * 6 / 3")


@pytest.mark.parametrize("formula, letter, turned", [
    ("S = v * t", "t", "t = S / v"), ("c = a + b", "a", "a = c - b"),
    ("y = k * x + b", "x", "x = (y - b) / k")])
def test_a_formula_is_turned_by_its_structure(formula, letter, turned):
    assert Signs.learn(SIGNS).turned(formula, letter) == turned


@pytest.mark.parametrize("turn, said", [
    ("Сколько будет 2+3?", "2 + 3 = 5"), ("x + 2 = 5, чему равен x?", "x = 3"),
    ("S = v * t. Как найти t?", "t = S / v"), ("Чему равно (2 + 3) × 4?", "(2 + 3) * 4 = 20"),
    ("2 + 2 = 5?", "2 + 2 = 4"), ("9-5 работаешь?", None), ("кто-то тут?", None),
    ("счёт 3:2, да?", None), ("5 - 2", None)])
def test_a_line_of_signs_in_a_turn(turn, said):
    assert written.answered(turn) == said


# --- told stories ------------------------------------------------------------------------------

def test_tasks_the_lesson_never_told_are_solved_and_none_is_answered_wrong():
    known, counts = asked.lesson().stories, Counter()
    for _, story, question, wanted in rows("reckoning_exam.txt"):
        known.supposed = None
        got = solve(known, story, question)
        # («Осталось?» after a doing it was never told of: less by so many, and said as a guess)
        counts["right" if got == wanted else "silent" if got in "?!" else
               "supposed" if known.supposed and "осталось" in question else f"{story} {got}"] += 1
    assert set(counts) <= {"right", "silent", "supposed"} and counts["right"] >= 267
    assert counts["supposed"] <= 4


@pytest.mark.parametrize("story, question, wanted", [
    ("У Лены было 800 рублей. Одна ручка стоит 30 рублей. Лена купила 9 ручек.",
     "Сколько рублей осталось у Лены?", "530"),  # what one formula gives is told to the next
    ("Сок стоит 80 рублей. Хлеб стоит 50 рублей. Ира купила 2 сока и 4 хлеба.",
     "Сколько рублей заплатила Ира?", "360"),
    ("Автобус едет 60 километров в час. Автобус ехал 2 часа. Потом автобус едет 40 километров в "
     "час. Автобус ехал 3 часа.", "Сколько километров проехал автобус?", "240"),
    ("Маляр красит 4 стены в день. Маляр работал 6 дней.", "Сколько стен покрасил маляр?", "24"),
    ("У Лены было 800 рублей. Лена купила 9 ручек.", "Сколько рублей осталось у Лены?", "?"),
    ("Ручка стоит 30 рублей. У Лены 9 ручек.", "Сколько рублей у Лены?", "?"),
    ("У Лены 12 роз и 3 подруги.", "Сколько роз у каждой подруги?", "?"),
])
def test_formulas_stand_on_one_another_and_words_new_to_them(story, question, wanted):
    assert solve(asked.lesson().stories, story, question) == wanted


def test_what_is_told_beside_another_heap_is_said_so():
    (thought,) = read("У Веры на 6 бусин больше, чем у Инны.")
    assert realize_thought(thought)[0].text == "У Веры на 6 бусин больше, чем у Инны."


def test_a_new_word_is_understood_from_two_cases():
    known = asked.lesson()
    stories = Stories(dict(known.stories.effects), list(known.stories.formulas))
    new = rows("reckoning_new_word.txt")
    exam = [r for r in new if r[0][0] != "+"]
    assert {solve(stories, *r[1:3]) for r in exam} == {"?"}
    stories.add([(*asked.told_in(r[0][1:], r[1], known.numbers), int(r[2]))
                 for r in new if r[0][0] == "+"])
    assert [solve(stories, *r[1:3]) for r in exam] == [r[3] for r in exam]


def test_an_amount_that_went_past_stops_the_reckoning():
    assert asked.told_in("У Пети было 9 яблок. Бла 4 бла.", "Сколько яблок у Пети?",
                         asked.lesson().numbers) is None


@pytest.mark.parametrize("told, question, said", [
    (["У Пети было 5 яблок.", "Петя отдал Оле 2 яблока."], "Сколько яблок у Пети?",
     "У Пети 3 яблока."),
    (["У Пети было 5 яблок.", "Петя отдал Оле 2 яблока."], "Сколько яблок получила Оля?",
     "Оля получила 2 яблока."),
    (["Одна булка стоит 90 тенге.", "Игорь купил 4 булки."], "Сколько тенге заплатил Игорь?",
     "Игорь заплатил 360 тенге."),
    (["У Пети было 3 яблока.", "Петя отдал Оле 7 яблок."], "Сколько яблок осталось у Пети?",
     "Петя не мог отдать Оле 7 яблок."),
    (["У Айдара было 500 тенге.", "Одна тетрадь стоит 45 тенге.", "Айдар купил 8 тетрадей."],
     "Сколько тенге было у Айдара?", "У Айдара было 500 тенге."),
])
def test_a_question_of_how_many_is_answered_from_the_records(told, question, said):
    from debilgi.language.semantic_graph import moves_on_records

    facts = tuple(t for line in told for t in read(line))
    (one,) = read(question)
    kind, thought = moves_on_records(one, facts, single=frozenset())[0]
    assert (realize_thought(thought)[0].text if kind == "answer" else None) == said


def test_of_two_together():
    from debilgi.language.semantic_graph import moves_on_records

    facts = (*read("У Алии 12 книг."), *read("У Дамира 30 книг."))
    one = asked.asked_of_both(read("Сколько книг у Алии и Дамира вместе?"))
    (kind, thought), *_ = moves_on_records(one, facts, single=frozenset())
    assert kind == "answer" and realize_thought(thought)[0].text == "У Алии и у Дамира 42 книги."


def test_with_an_unheard_line_beside_the_records_nothing_is_reckoned():
    (question,) = read("Сколько яблок осталось у Пети?")
    facts = [("e1", t) for t in read("У Пети было 9 яблок.")]
    heard = [("e1", "У Пети было 9 яблок.")]
    assert not asked.unheard(question, heard, facts)
    assert not asked.unheard(question, [*heard, ("e2", "Мне 25 лет, кстати")], facts)
    assert asked.unheard(question, [*heard, ("e2", "Он отдал 2")], facts)


def test_without_the_flag_or_a_lesson_nothing_is_reckoned(monkeypatch, tmp_path):
    from debilgi.language.semantic_graph import moves_on_records

    facts = (*read("У Пети было 5 яблок."), *read("Петя отдал Оле 2 яблока."))
    (question,) = read("Сколько яблок осталось у Пети?")
    monkeypatch.setenv(asked.ENV_LESSON, str(tmp_path / "none.txt"))
    assert moves_on_records(question, facts, single=frozenset())[0][0] != "answer"
    monkeypatch.delenv(asked.ENV_LESSON)
    monkeypatch.setenv("DEBILGI_THOUGHT_NUMBERS", "0")
    assert moves_on_records(question, facts, single=frozenset())[0][0] != "answer"


# --- what the stories taught the ear -----------------------------------------------------------

def shape(line):
    return [(t.predicate.lemma, {d.role: " ".join([
        *(m.surface for m in d.argument.modifiers), d.argument.head.lemma])
        for d in t.dependencies}) for t in read(line)]


@pytest.mark.parametrize("line, expected", [
    ("Петя отдал Оле ключ, а потом нашёл хлеб.", [
        ("отдать", {"subject": "петя", "direct_object": "ключ", "indirect_object": "оля"}),
        ("найти", {"subject": "петя", "direct_object": "хлеб", "manner": "потом"})]),
    ("Саша нашла 5 каштанов и отдала Мише 2 каштана.", [
        ("найти", {"subject": "саша", "direct_object": "5 каштан"}),
        ("отдать", {"subject": "саша", "direct_object": "2 каштан", "indirect_object": "миша"})]),
    ("Маша купила цветы, пришла мама.", [
        ("купить", {"subject": "маша", "direct_object": "цветок"}),
        ("прийти", {"subject": "мама"})]),
    ("Бабушка отдала внуку 7 пирожков, а у бабушки было 20 пирожков.", [
        ("отдать", {"subject": "бабушка", "direct_object": "7 пирожок",
                    "indirect_object": "внук"}),
        ("быть", {"subject": "20 пирожок", "topic": "бабушка"})]),
    ("Город отдал школе деньги.", [
        ("отдать", {"subject": "город", "direct_object": "деньга", "indirect_object": "школа"})]),
    ("У Гоши было 8 шаров и 3 кубика.", [
        ("быть", {"subject": "8 шаров", "topic": "гоша"}),
        ("быть", {"subject": "3 кубик", "topic": "гоша"})]),
    ("У Аружан есть кот.", [("быть", {"subject": "кот", "topic": "аружан"})]),
    ("Сколько километров проехал поезд?", [
        ("проехать", {"subject": "поезд", "direct_object": "сколько километр"})]),
    ("Сколько стоит хлеб?", [("стоить", {"subject": "хлеб", "manner": "сколько"})]),
    ("Население составляет 1207 человек.", [
        ("составлять", {"subject": "население", "direct_object": "1207 человек"})]),
])
def test_lines_the_ear_had_lost(line, expected):
    assert shape(line) == expected


@pytest.mark.parametrize("text, doer", [
    ("Петя дома. Потом он ушёл.", "петя"),
    ("Света устала в итоге. Он ушёл.", "он"),
    ("Вы хитрец. Он ушёл.", "он"),
    ("Петя отдал Васе мяч. Он упал.", "он"),  # which of the three is not told
    ("Дима продал гараж. Он купил машину.", "дима")])
def test_who_he_is_was_named_before(text, doer):
    from debilgi.language.semantic_graph import extract_meanings

    doers = {d.argument.head.lemma for r in extract_meanings(text, "e") for t in r.conclusions
             if t.predicate.lemma in {"уйти", "упасть", "купить"}
             for d in t.dependencies if d.role == "subject"}
    assert doers == {doer}


@pytest.mark.parametrize("asked_so, said", [
    # a piece torn off is another sum: silence is better
    ("Сколько будет 2.5 * 4?", None), ("Сколько будет 2,5 * 4?", None),
    ("Сколько будет 1.5 + 2.5?", None), ("Сколько будет 10.5 - 3?", None),
    ("1/2 + 1/2 = ?", None), ("Сколько будет 1 000 + 5?", None), ("Сколько будет -5 + 8?", None),
    ("2^3 + 1 = ?", None), ("Сколько будет 100 - 20%?", None), ("√9 + 16 = ?", None),
    ("Сколько будет минус 5 + 8?", None), ("Сколько будет корень из 9 + 16?", None),
    ("Сколько будет 2 + 3 в квадрате?", None), ("2x + 4 = 10, чему равен x?", None),
    ("Сколько будет 1 + 2 + 3 + 4 и так до ста?",
     "1 + 2 + 3 + … + 100 = (100 + 100 * 100) / 2 = 5050"), ("1 + 2 + 3 и так далее?", None),
    ("1+2+3+...+100?", "1 + 2 + 3 + … + 100 = (100 + 100 * 100) / 2 = 5050"),
    ("Сколько будет «2 + 3»?", "2 + 3 = 5"), ("2 + 3 - это сколько?", "2 + 3 = 5"),
    # what is given is put in its place in the formula
    ("F = m * a. m = 5, a = 10. Чему равно F?", "F = 50"),
    ("F = m * a. F = 50, a = 10. Чему равно m?", "m = 5"),
    ("Чему равно F = m * a при m = 5 и a = 10?", "F = 50"),
    ("v = u + a * t. u = 2, a = 3, t = 4. Чему равно v?", "v = 14"),
    ("S = v * t. v = 5 км/ч, t = 30 мин. Чему равно S?", None),
    ("S = v * t. v = 5, k = 4. Чему равно S?", "t = ?"),
    ("S = v * t. v = 2.5, t = 4. Чему равно S?", None),
    ("а = б + в, как найти б в этой формуле?", "б = а - в"),
    ("S = v * t. Как найти s?", "S = v * t"),
])
def test_a_sum_is_taken_whole_or_not_at_all(asked_so, said):
    assert written.answered(asked_so) == said


@pytest.mark.parametrize("story, question, wanted", [
    ("У Пети было 80 литров воды. Петя отдал 25 литров воды. Петя нашёл 10 литров воды.",
     "Сколько литров воды стало у Пети?", "65"),
    ("У Оли 3 пачки чая. Оля купила 2 пачки кофе.", "Сколько пачек чая у Оли?", "3"),
    ("Пачка чая стоит 200 рублей. Оля купила 3 пачки соли.", "Сколько рублей заплатила Оля?",
     "?"),
    ("У Пети 3 красных яблока. У Пети 2 зелёных яблока.", "Сколько яблок у Пети?", "5"),
    ("У Пети было 7 красных яблок и 4 зелёных яблока. Петя отдал Оле 2 красных яблока.",
     "Сколько зелёных яблок осталось у Пети?", "4"),
    ("Повар съел 2 тарелки супа и 3 тарелки каши.", "Сколько тарелок каши съел повар?", "3"),
    ("В бочке было 80 литров воды. Садовник взял 25 литров воды.",
     "Сколько литров воды осталось в бочке?", "55"),
    # out of which of them he took it was not said
    ("В бочке было 80 литров воды. В баке было 60 литров воды. Садовник взял 25 литров воды.",
     "Сколько литров воды осталось в бочке?", "?"),
    # (found, they are not out of the heap told of)
    ("У Глеба было 20 шаров. Клоун нашёл 7 шаров.", "Сколько шаров у Глеба?", "20"),
])
def test_sorts_of_a_thing_are_held_apart(story, question, wanted):
    assert solve(asked.lesson().stories, story, question) == wanted


@pytest.mark.parametrize("line, done_to_it", [
    ("Повар взял половину яиц.", "?"), ("Повар взял все яйца.", "?"), ("Яйца разбились.", "?"),
    ("Повар положил ещё столько же.", "?"), ("Повар взял половину.", "?"),
    ("Он взял почти все яйца.", "?"), ("Повар любит яйца.", "24"), ("Повар спит.", "24"),
])
def test_what_was_done_and_not_understood_leaves_the_answer_open(line, done_to_it):
    assert solve(asked.lesson().stories, f"В корзине 24 яйца. {line}",
                 "Сколько яиц в корзине?") == done_to_it


def test_a_line_not_understood_beside_the_heap_stops_the_reckoning():
    (question,) = read("Сколько груш осталось у Пети?")
    facts = [("e1", t) for t in read("У Пети было 10 груш.")]
    told = [("e1", "У Пети было 10 груш.")]
    assert asked.unheard(question, [*told, ("e2", "Он съел почти все груши.")], facts)
    assert not asked.unheard(question, [*told, ("e2", "круто")], facts)


def test_a_range_is_not_its_first_number():
    assert not read("Комар делает 500 — 600 взмахов.")


def test_a_lesson_heard_with_other_ears_is_learnt_anew(monkeypatch):
    asked._learnt.cache_clear()
    with monkeypatch.context() as deaf:
        for flag in THOUGHT_FLAGS:
            deaf.delenv(f"DEBILGI_THOUGHT_{flag}")
        asked.lesson()
    assert solve(asked.lesson().stories, "У Пети 3 яблока. У Оли 2 яблока.",
                 "Сколько яблок у Пети и Оли вместе?") == "5"


def test_a_persons_other_lines_are_no_part_of_the_story():
    (question,) = read("Сколько у меня яблок?")
    facts = [("e1", t) for t in read("У меня 5 яблок.")]
    heard = [("e1", "У меня 5 яблок."), ("e2", "Я очень много читаю ваще такие штуки"),
             ("e3", "Спать хочу")]
    assert not asked.unheard(question, heard, facts)
    assert asked.unheard(question, [*heard, ("e4", "Я съел почти все яблоки.")], facts)


@pytest.mark.parametrize(("since", "changed"), [
    ("Груши сгнили.", True), ("Петя съел 3 груши.", False), ("Петя любит груши.", False),
    ("Петя уснул.", False),
])
def test_what_was_done_with_it_since_makes_the_amount_told_unknown(since, changed):
    (question,) = read("Сколько груш у Пети?")
    assert asked.changed_since(question, [*read("У Пети 10 груш."), *read(since)]) is changed


@pytest.mark.parametrize("story, question, wanted", [
    ("Один билет стоит 300 рублей.", "Сколько рублей стоят 3 билета?", "900"),
    ("Билет стоит 300 рублей.", "Сколько стоят 5 билетов?", "1500"),
    ("Один ящик весит 12 килограммов.", "Сколько весят 7 ящиков?", "84"),
    ("В одной коробке 6 яиц.", "Сколько яиц в 4 коробках?", "24"),
    ("На одной полке 9 книг.", "Сколько книг на шести полках?", "54"),
    # how many so much is enough for
    ("Один билет стоит 300 рублей.", "Сколько билетов можно купить на 900 рублей?", "3"),
    ("Булка стоит 40 рублей.", "Сколько булок можно купить за 200 рублей?", "5"),
    # so many of them together: one is found first
    ("3 билета стоят 900 рублей.", "Сколько стоит один билет?", "300"),
    ("3 билета стоят 900 рублей.", "Сколько стоят 5 билетов?", "1500"),
    ("В 5 пакетах 40 конфет.", "Сколько конфет в 3 пакетах?", "24"),
    ("7 тетрадей стоят 420 тенге.", "Сколько стоит одна тетрадь?", "60"),
    # what another thing costs, or how many someone has, is nothing to it
    ("Хлеб стоит 200 тенге. Молоко стоит 400 тенге.", "Сколько стоят 3 хлеба?", "600"),
    ("У Пети 3 билета. Билет стоит 100 рублей.", "Сколько стоят 5 билетов?", "500"),
    ("Пачка чая стоит 500 тенге.", "Сколько стоят 4 пачки чая?", "2000"),
    # doings that do not go alike for each, sums that do not come out, other things
    ("3 мальчика съели 6 яблок.", "Сколько яблок съели 5 мальчиков?", "?"),
    ("3 мальчика съели 6 яблок.", "Сколько яблок съел один мальчик?", "?"),
    ("2 кошки спят 5 часов.", "Сколько часов спят 4 кошки?", "?"),
    ("3 билета стоят 901 рубль.", "Сколько стоят 5 билетов?", "?"),
    ("Хлеб стоит 200 тенге. Хлеб стоит 300 тенге.", "Сколько стоят 3 хлеба?", "?"),
    ("Красный шар стоит 20 рублей. Синий шар стоит 30 рублей.", "Сколько стоят 2 шара?", "?"),
    ("В одной коробке 6 яиц.", "Сколько яиц в 3 корзинах?", "?"),
])
def test_what_several_come_to_by_what_one_does(story, question, wanted):
    assert solve(asked.lesson().stories, story, question) == wanted


@pytest.mark.parametrize("line, doer, done_to", [
    ("3 мальчика съели 6 яблок.", "мальчик", "яблоко"),
    ("3 яблока весят 900 граммов.", "яблоко", "грамм"),
    ("Сколько яблок съели 3 мальчика?", "мальчик", "яблоко"),
    ("Сколько мальчиков съели 6 яблок?", "мальчик", "яблоко"),
])
def test_of_two_counted_things_one_does_it(line, doer, done_to):
    (thought,) = read(line)
    assert {d.role: d.argument.head.lemma for d in thought.dependencies} == {
        "subject": doer, "direct_object": done_to}


def test_a_form_of_two_verbs_is_the_one_that_tells_so_much():
    assert [t.predicate.lemma for t in read("3 билета стоят 900 рублей.")] == ["стоить"]
    assert [t.predicate.lemma for t in read("3 машины стоят во дворе.")] == ["стоять"]


@pytest.mark.parametrize("line", [
    "Сколько груш купила Оля на 60 рублей?", "Сколько билетов можно купить на 900 рублей?"])
def test_the_other_amount_stays_in_the_question(line):
    (thought,) = read(line)
    assert thought.clause_kind == "question" and thought.focus_role == "direct_object"
    assert [d.argument.head.surface for d in thought.dependencies if d.role == "unread"] == [
        "на 60 рублей" if "60" in line else "на 900 рублей"]


def test_what_was_bought_for_so_much_is_not_told_of_another_amount():
    from debilgi.language.semantic_graph import moves_on_records

    facts = tuple(read("Оля купила 3 груши на 6 рублей."))

    def asked_of(line):
        kind, thought = moves_on_records(read(line)[0], facts, single=frozenset())[0]
        return kind, [d.argument.head.surface for d in thought.dependencies if d.role == "unread"]

    assert asked_of("Сколько груш купила Оля на 6 рублей?") == ("answer", ["на 6 рублей"])
    assert asked_of("Сколько груш купила Оля на 60 рублей?")[0] == "unknown"


@pytest.mark.parametrize("story, question, answer", [
    ("Тетрадь стоит 40 рублей.", "Сколько тетрадей можно купить на 100 рублей?", 2),
    ("Тетрадь стоит 40 рублей.", "Сколько тетрадей можно купить на 120 рублей?", 3),
    ("Билет стоит 300 рублей.", "Сколько билетов можно купить на 200 рублей?", 0),
    ("3 билета стоят 900 рублей.", "Сколько билетов можно купить на 1500 рублей?", 5),
    ("3 билета стоят 900 рублей.", "Сколько стоит один билет?", 300),
])
def test_the_most_there_can_be(story, question, answer):
    from debilgi.reckoning.asked import lesson, told_in

    known = lesson()
    assert known.stories.answer(*told_in(story, question, known.numbers)) == answer


def test_what_does_not_come_out_even_is_not_told_of_each():
    from debilgi.reckoning.asked import lesson, told_in
    from debilgi.reckoning.stories import CannotBe

    known = lesson()
    assert known.stories.most == {"можно"}
    with pytest.raises(CannotBe):
        known.stories.answer(*told_in(
            "7 яблок раздали 2 детям поровну.", "Сколько яблок получил каждый?", known.numbers))
