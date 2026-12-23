"""Pieces people leave unsaid (``DEBILGI_THOUGHT_FRAGMENTS``): a bare «да»/«нет» or a bare
noun phrase answers the question just heard, a verbless question about a person asks where
they are, and a past verb without a subject is the speaker's own. Off: read as before."""

import pytest

from debilgi.language import structured_utterance
from debilgi.language.semantic_graph import parse_proposition, read_thoughts


@pytest.fixture(autouse=True)
def fresh_reading():
    # the readings are memoized by their arguments, not by the flag
    def clear():
        parse_proposition.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def language(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_WIDE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_FRAGMENTS", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_PARTS", raising=False)


@pytest.fixture
def fragments(language, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_FRAGMENTS", "1")


def shape(thoughts):
    return [(t.clause_kind, t.negated, t.predicate.lemma,
             [(d.role, d.argument.head.lemma) for d in t.dependencies]) for t in thoughts]


def answer(question, reply):
    heard = read_thoughts(question, perspective="agent")
    return shape(read_thoughts(reply, perspective="user", heard=heard))


def test_off_the_reader_reads_as_before(language):
    assert answer("Ты замужем?", "Нет") == []
    assert shape(read_thoughts("Школу закончил")) == []
    assert shape(read_thoughts("Ты откуда?", perspective="agent")) == []


def test_a_bare_yes_or_no_answers_the_yes_no_question_heard(fragments):
    assert answer("Ты замужем?", "Нет") == [
        ("statement", True, "быть", [("subject", "ты"), ("predicate_complement", "замужем")])]
    assert answer("Ты замужем?", "Да)") == [
        ("statement", False, "быть", [("subject", "ты"), ("predicate_complement", "замужем")])]
    # «нет» to a question with «не» keeps the «не»; «да» to it can mean either
    assert answer("Не приезжал?", "Нет") == [("statement", True, "приезжать", [("subject", "ты")])]
    assert answer("Не приезжал?", "Да") == []
    # only a bare answer: words of content after the yes are read on their own
    assert answer("Ты замужем?", "Да, конечно") == answer("Ты замужем?", "Да")


def test_a_bare_noun_answers_any_question_heard(fragments):
    assert answer("Кем работает твой отец?", "Врачом") == [
        ("statement", False, "работать", [("subject", "отец"), ("direct_object", "врач")])]
    assert answer("Где живёт твой брат?", "В Туле") == [
        ("statement", False, "жить", [("subject", "брат"), ("location", "тула")])]
    # a greeting after a question answers nothing
    assert answer("Какая твоя мечта?", "Привет") == []


def test_a_verbless_question_about_a_person_asks_where(fragments):
    asked = shape(read_thoughts("Ты откуда?", perspective="agent"))
    assert asked == [("question", False, "быть", [("subject", "ты"), ("location", "откуда")])]
    assert answer("Ты откуда?", "Из Москвы") == [
        ("statement", False, "быть", [("subject", "ты"), ("location", "москва")])]


def test_a_past_verb_without_a_subject_is_the_speakers(fragments):
    # a person's words in the agent's view: the person is «ты», the agent «я»
    assert shape(read_thoughts("Школу закончил")) == [
        ("statement", False, "закончить", [("subject", "ты"), ("direct_object", "школа")])]
    assert shape(read_thoughts("Был в Китае?"))[0][3][0] == ("subject", "я")
    # not when a noun of the line can be the subject, nor when the turn heard is about another
    assert shape(read_thoughts("Петя пришёл и ушёл")) == [
        ("statement", False, "прийти", [("subject", "петя")])]
    assert answer("Сын приехал?", "Не приезжал") == []
    assert shape(read_thoughts("Много где работал"))[0][3][0] == ("subject", "ты")


def test_the_unsaid_copula_of_an_answer_is_the_asked_predicate(language, monkeypatch):
    from debilgi.cognition.dialogue_tasks import evaluate_task_progress, infer_dialogue_task

    monkeypatch.setenv("DEBILGI_THOUGHT_FRAGMENTS", "1")
    task = infer_dialogue_task("Откуда я?", source_event_id="asked")
    assert task.goal == "answer_question" and task.objective.predicate == "быть"
    grounded = {"premises": ("kept answer",), "answer_slot": "откуда"}
    on = evaluate_task_progress(task, "Ты из Москвы.", grounded).score
    monkeypatch.delenv("DEBILGI_THOUGHT_FRAGMENTS")
    off = evaluate_task_progress(task, "Ты из Москвы.", grounded).score
    # the gate (0.45) is the arbiter's; the answer now meets it, and did not before
    assert off < 0.45 <= on


def test_a_bare_ne_is_the_answer_word(fragments):
    # «Не, я из Бишкека»: «не» with nothing after it to negate is «нет», a correction
    structure = structured_utterance.analyze_structured_utterance("Не, я живу в Бишкеке")
    assert structure.corrections and structure.tokens[0].lemma == "нет"
    assert structure.tokens[0].surface == "не"
    # «не» before the word it negates stays a negation
    kept = structured_utterance.analyze_structured_utterance("Я не живу в Бишкеке")
    assert not kept.corrections and kept.tokens[1].lemma == "не"


def test_a_bare_ne_off_stays_a_particle(language):
    structure = structured_utterance.analyze_structured_utterance("Не, я живу в Бишкеке")
    assert not structure.corrections and structure.tokens[0].lemma == "не"


def test_an_unknown_word_at_the_edge_is_about_the_talk(fragments):
    assert shape(read_thoughts("Я живу в Омске кст", perspective="user")) == [
        ("statement", False, "жить", [("subject", "ты"), ("location", "омск")])]


def test_a_number_counts_the_word_after_it(fragments):
    [thought] = read_thoughts("Я знаю 4 языка", perspective="user")
    obj = thought.dependencies[1].argument
    assert (obj.head.lemma, obj.head.surface, [m.lemma for m in obj.modifiers]) == (
        "язык", "языка", ["4"])
    [having] = read_thoughts("У меня есть 3 брата", perspective="user")
    assert shape([having]) == [
        ("statement", False, "быть", [("subject", "брат"), ("topic", "ты")])]


def test_numbers_off_are_not_read(language):
    assert read_thoughts("Я знаю 4 языка", perspective="user") == ()


def test_my_brother_is_one_person(fragments):
    from debilgi.language.semantic_graph import moves_on_records

    records = tuple(read_thoughts("Мой брат Петя живёт в Туле", perspective="user"))
    [question] = read_thoughts("Где живёт мой брат?", perspective="user")
    kind, answer = moves_on_records(question, records)[0]
    assert kind == "answer"
    assert [(d.role, d.argument.head.lemma) for d in answer.dependencies] == [
        ("subject", "брат"), ("location", "тула")]
