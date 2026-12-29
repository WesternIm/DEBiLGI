"""Things put in order (``DEBILGI_THOUGHT_SCALES``): what a comparison says is read whole, what
follows from it answers, and what does not follow is not said."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def read(line):
    from debilgi.language.semantic_graph import read_thoughts

    return read_thoughts(line, perspective="other")


def shape(line):
    return [(t.predicate.lemma, t.negated, {
        d.role: " ".join([*(m.lemma for m in d.argument.modifiers), d.argument.head.lemma,
                          *(m.lemma for m in d.argument.postmodifiers)])
        for d in t.dependencies}) for t in read(line)]


def answers(told, asked):
    from debilgi.language.semantic_graph import hedged, moves_on_records

    said = []
    for question in read(asked):
        for kind, thought in moves_on_records(question, read(told), single=frozenset()):
            if kind == "guess":
                thought = hedged(thought, (("наверное", 3),))
            if kind in {"answer", "guess"} and (surfaces := realize_thought(thought)):
                said.append(surfaces[0].text)
    return said


@pytest.mark.parametrize("line, expected", [
    ("Самолёт летит быстрее вертолёта.", [("лететь", False, {
        "subject": "самолёт", "manner": "быстрый", "comparison": "вертолёт"})]),
    ("Катя ниже Светы.", [("быть", False, {
        "subject": "катя", "predicate_complement": "низкий", "comparison": "света"})]),
    ("Волк сильнее лисы, а лиса сильнее зайца.", [
        ("быть", False, {"subject": "волк", "predicate_complement": "сильный",
                         "comparison": "лиса"}),
        ("быть", False, {"subject": "лиса", "predicate_complement": "сильный",
                         "comparison": "заяц"})]),
    ("Масса груза равна 15 кг.", [("быть", False, {
        "subject": "масса груз", "predicate_complement": "15 кг"})]),
    ("Моей бабушке 70 лет.", [("быть", False, {
        "subject": "70 год", "indirect_object": "мой бабушка"})]),
    ("Какая глубина у озера?", [("быть", False, {
        "subject": "глубина озеро", "predicate_complement": "какой"})]),
])
def test_a_whole_comparison_or_number_is_read(line, expected):
    assert shape(line) == expected


@pytest.mark.parametrize("line", [
    "Он больше не пьёт кофе.", "Паспорт скорее всего.", "Ты работаешь уже?",
    "Я люблю побольше чеснока.", "И что дальше?", "Комп проработал больше года.",
    "Я 189 ростом.", "Ёлки 3 посмотрел.", "Я закончил 11 класс.", "Какой марки машина?",
    "Мне стало намного лучше.", "В 2000 году.",
])
def test_what_only_looks_like_a_comparison_is_left_to_other_readers(line):
    from debilgi.language.scales import read_ordered

    assert read_ordered(line) == ()


@pytest.mark.parametrize("told, asked, expected", [
    ("Волк сильнее лисы. Лиса сильнее зайца.", "Волк сильнее зайца?", ["Волк сильнее зайца."]),
    ("Волк сильнее лисы. Лиса сильнее зайца.", "Заяц сильнее волка?",
     ["Заяц не сильнее волка."]),
    ("Волк сильнее лисы. Лиса сильнее зайца. Заяц сильнее мыши.", "Волк сильнее мыши?",
     ["Волк сильнее мыши."]),
    ("Рома не выше Глеба. Глеб не выше Игоря.", "Рома выше Игоря?", ["Рома не выше Игоря."]),
    ("Рома выше Глеба. Глеб не ниже Игоря.", "Кто выше Глеба?", ["Рома выше Глеба."]),
    ("Плотность дерева меньше плотности воды. Плотность железа больше плотности воды.",
     "Плотность железа больше плотности дерева?", ["Плотность железа больше плотности дерева."]),
    ("Глеб весит 95 кг. Рома весит 80 кг.", "Кто весит больше?", ["Глеб весит больше."]),
    ("Глеб весит 95 кг. Рома весит 80 кг.", "Рома весит больше Глеба?",
     ["Рома не весит больше Глеба."]),
    ("Длина моста 90 метров. Длина тоннеля 400 метров.", "Длина тоннеля больше длины моста?",
     ["Длина тоннеля больше длины моста."]),
    ("Волк сильнее лисы. Лиса сильнее зайца.", "Кто сильнее всех?",
     ["Наверное, волк сильнее всех."]),
    ("Моей бабушке 70 лет.", "Сколько лет моей бабушке?", ["Моей бабушке 70 лет."]),
])
def test_what_follows_answers(told, asked, expected):
    assert answers(told, asked) == expected


def test_all_who_are_over_one_are_named():
    assert sorted(answers("Волк сильнее лисы. Лиса сильнее зайца.", "Кто сильнее зайца?")) == [
        "Волк сильнее зайца.", "Лиса сильнее зайца."]


@pytest.mark.parametrize("told, asked", [
    # a circle orders nobody in it
    ("Рома выше Глеба. Глеб выше Игоря. Игорь выше Ромы.", "Кто выше всех?"),
    # another quality, another measure, another unit
    ("Рома выше Глеба. Глеб выше Игоря.", "Рома старше Игоря?"),
    ("Глеб весит 95 кг. Рома весит 80 фунтов.", "Кто весит больше?"),
    ("Длина моста 90 метров. Ширина тоннеля 400 метров.", "Длина моста больше ширины тоннеля?"),
    # nobody told of the two together
    ("Рома выше Глеба. Игорь выше Глеба.", "Рома выше Игоря?"),
    ("Рома выше Глеба. Игорь выше Глеба.", "Кто выше всех?"),
    ("Рома не выше Глеба.", "Глеб выше Ромы?"),
    # one number is no comparison
    ("Глеб весит 95 кг.", "Кто весит больше?"),
])
def test_what_does_not_follow_is_not_said(told, asked):
    assert answers(told, asked) == []


def test_two_qualities_are_tied_only_by_what_was_told(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_ASKING", "0")  # (else the lesson of views tells it)
    told = "Рома старше Глеба. Глеб младше Ромы. Игорь старше Димы. Дима младше Игоря. "
    assert answers(told + "Света старше Нины.", "Нина младше Светы?") == [
        "Наверное, Нина младше Светы."]
    assert answers("Рома старше Глеба. Глеб младше Ромы. Света старше Нины.",
                   "Нина младше Светы?") == []


def test_the_other_end_of_a_scale_is_known_from_the_lesson(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_ASKING", "1")
    assert answers("Света старше Нины.", "Нина младше Светы?") == ["Нина младше Светы."]


def test_off_nothing_is_read_or_ordered(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_SCALES", "0")
    # (only that it flies, with «быстрее вертолёта» kept as not understood)
    assert all("unread" in roles for *_, roles in shape("Самолёт летит быстрее вертолёта."))
    assert answers("Волк сильнее лисы. Лиса сильнее зайца.", "Волк сильнее зайца?") != [
        "Волк сильнее зайца."]


def test_a_whole_question_after_an_answer_is_no_complaint_about_it():
    from debilgi.language.dialogue_acts import analyze_turn_form

    def kind(text):
        return analyze_turn_form(text, addressed=True, follows_bot=True,
                                 previous_bot_text="Рост Ани 170 см.").kind

    assert kind("Какой рост у Оли?") == "question"
    assert kind("Какой рост?") == "repair"


def test_memory_answers_only_what_was_asked():
    from types import SimpleNamespace

    from debilgi.language.scales import told_to

    claims = [SimpleNamespace(thought=t) for t in read(
        "Сумма счёта 5000 рублей. Сумма договора 4000 рублей.")]
    assert told_to("Какая сумма договора?", claims) == (claims[1],)
    assert told_to("Сумма счёта больше суммы договора?", claims) == ()
    assert told_to("Кто весит больше?", claims) == ()
    assert told_to("Где живёт Рома?", claims) is None
    assert told_to("Сумма счёта 5000 рублей.", claims) is None


def test_an_answer_the_thought_found_is_not_weighed_by_its_words():
    from types import SimpleNamespace

    from debilgi.cognition.dialogue_tasks import evaluate_task_progress

    objective = SimpleNamespace(
        required_response_act="answer", question_word="какой", missing_slots=(),
        focus_terms=("рост", "аня"), predicate=None, target_event_id=None)
    task = SimpleNamespace(kind="information_need", goal="answer_question", objective=objective,
                           source_event_id="e", focus_terms=("рост", "аня"))
    found = {"derivation": "infer_on_records", "premises": (object(),)}
    assert evaluate_task_progress(task, "Рост Ани 170 см.", found).score >= 0.45
    assert evaluate_task_progress(task, "Рост Ани 170 см.", found).score >= 0.45


def test_the_later_word_about_two_things_holds():
    told = "Петя старше Васи. Вася старше Пети."
    assert answers(told, "Кто старше?") == ["Вася старше."]
    assert answers(told, "Петя старше Васи?") == ["Петя не старше Васи."]


def test_a_name_that_is_first_of_all_another_word_is_a_name():
    assert answers("Дима выше Коли. Коля выше Вити.", "Витя выше Димы?") == ["Витя не выше Димы."]


def test_whom_one_is_compared_with_is_said_too():
    assert answers("Дима старше Коли.", "Кто такой Дима?") == ["Дима старше Коли."]


def test_what_is_asked_of_the_two_in_talk_is_left_to_the_claims():
    from types import SimpleNamespace

    from debilgi.language.scales import read_ordered, told_to

    # a claim is kept as it is said back: «старше тебя»
    claims = [SimpleNamespace(thought=t) for t in read_ordered("Мой брат старше меня.", "user")]
    assert told_to("Кто старше меня?", claims) == tuple(claims)


def test_a_question_with_whose_it_is_is_no_complaint():
    from debilgi.language.dialogue_acts import analyze_turn_form

    assert analyze_turn_form("Какая моя кошка?", addressed=True, follows_bot=True,
                             previous_bot_text="Дима старше Коли.").kind == "question"
