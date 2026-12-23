"""A piece the reader has no place for stays with the thought word for word."""

import os

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import moves_on_records, read_thoughts
from debilgi.language.unread_parts import without_marks

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "BELIEFS", "ROLES", "CONDITIONS",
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
    return [realize_thought(t)[0].text for t in _read(line)]


def _answers(told, asked):
    facts = tuple(t for line in told for t in _read(line))
    return [(kind, realize_thought(t)[0].text)
            for kind, t in moves_on_records(_read(asked)[0], facts) if kind != "step"]


def test_a_mark_stays_with_the_thing_it_stands_after():
    plain, marks = without_marks("2. Приказ № 14-К отменяет приказ № 09-К от 12.03.2026.")
    assert plain == "Приказ отменяет приказ."
    assert [(m.word, m.count, m.text) for m in marks] == [
        ("приказ", 1, "№ 14-К"), ("приказ", 2, "№ 09-К от 12.03.2026")]


@pytest.mark.parametrize("line, said", [
    ("Договор № 42-П подписала Смирнова.", "Смирнова подписала договор № 42-П."),
    ("Приказ № 14-К отменяет приказ № 09-К.", "Приказ № 14-К отменяет приказ № 09-К."),
    ("Поставщик передаёт товар в течение 15 рабочих дней.",
     "Поставщик передаёт товар в течение 15 рабочих дней."),
    ("Директор ТОО «Омега» утвердил приказ.", "Директор ТОО «Омега» утвердил приказ."),
    ("Сумма договора составляет 4 500 000 тенге.", "Сумма договора составляет 4 500 000 тенге."),
    ("Срок поставки составляет 20 дней.", "Срок поставки составляет 20 дней."),
    ("Только директор подписывает договоры свыше 1 000 000 тенге.",
     "Только директор подписывает договоры свыше 1 000 000 тенге."),
    ("Оплату не производят без подписи директора.",  # nobody named does it
     "Оплату не производят без подписи директора."),
])
def test_nothing_of_the_line_is_lost(line, said):
    assert _said(line) == [said]


@pytest.mark.parametrize("line", [
    "Назначить ответственным Козлова.",
])
def test_a_line_whose_meaning_would_change_stays_unread(line):
    assert _read(line) == ()


def test_the_answer_says_the_piece_it_rests_on():
    told = ["Договор № 42-П подписала Смирнова.", "Бухгалтер проверяет счёт в течение 3 дней."]
    assert _answers(told, "Кто подписал договор?") == [
        ("answer", "Смирнова подписала договор № 42-П.")]
    assert _answers(told, "Кто подписал договор № 42-П?") == [
        ("answer", "Смирнова подписала договор № 42-П.")]
    assert _answers(told, "Кто подписал договор № 43-П?")[0][0] == "unknown"
    assert _answers(told, "Кто проверяет счёт?") == [
        ("answer", "Бухгалтер проверяет счёт в течение 3 дней.")]


def test_a_condition_with_numbers_is_kept():
    (thought,) = _read("3. Если сумма счёта превышает 1 000 000 тенге, счёт согласует юрист.")
    assert thought.clause_kind == "content"
    assert "1 000 000 тенге" in realize_thought(thought)[0].text


def test_a_question_that_reads_both_ways_is_asked_the_way_that_has_an_answer():
    told = ["Приказ № 14-К отменяет приказ № 09-К."]
    assert _answers(told, "Что отменяет приказ № 14-К?") == [
        ("answer", "Приказ № 14-К отменяет приказ № 09-К.")]


def test_off_the_line_is_not_read(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_PARTS", "0")
    assert _read("Договор № 42-П подписала Смирнова.") == ()


def test_the_letter_of_a_number_is_not_a_preposition():
    from debilgi.language.surface_coherence import evaluate_surface

    line = "Приказ № 14-К отменяет договор № 42-П."
    assert "preposition_case_mismatch" not in evaluate_surface(line).hard_issues
    assert "preposition_case_mismatch" in evaluate_surface("Он пришёл к договор.").hard_issues


def test_sentences_of_a_chat_line_and_of_a_document():
    from debilgi.language.unread_parts import sentences_of

    assert sentences_of("я читаю книгу. я пишу письмо.") == ("я читаю книгу.", "я пишу письмо.")
    assert sentences_of("Мне 25. я живу тут") == ("Мне 25.", "я живу тут")
    assert sentences_of("3. Иванов А.С. подписал акт. 4. Счёт согласует юрист.") == (
        "Иванов А.С. подписал акт.", "Счёт согласует юрист.")
