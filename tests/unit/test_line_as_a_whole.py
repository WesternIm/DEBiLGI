"""When, how many, and what may not be taken for a fact (``DEBILGI_THOUGHT_PARTS``): times and
amounts keep their own places, and a thought its line speaks against is not kept."""

import pytest

from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import extract_meanings, moves_on_records, read_thoughts
from debilgi.language.soundness import doubts
from debilgi.language.time_spans import time_spans

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "CONTENT", "KNOWLEDGE", "ROLES",
          "FRAGMENTS", "READING", "WHOLE_LINE", "PARTS")


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def places(line):
    return [{d.role: " ".join(w.surface for w in (*d.argument.modifiers, d.argument.head))
             for d in t.dependencies} for t in read_thoughts(line, perspective="user")]


def answer(told, asked):
    facts = tuple(t for r in extract_meanings(told, "e", perspective="user")
                  for t in r.conclusions)
    move, said = moves_on_records(read_thoughts(asked, perspective="user")[0], facts)[0]
    return realize_thought(said)[0].text if move == "answer" else None


@pytest.mark.parametrize(("line", "role", "held"), [
    ("Оля купила 2 билета 7 мая.", "time", "7 мая"),
    ("Клиент вернул 3 коробки 12 марта.", "time", "12 марта"),
    ("Врач принял Олю во вторник.", "time", "во вторник"),
    ("Петя не писал уже неделю.", "time", "уже неделю"),
    ("Магазин вернул деньги через неделю.", "time", "через неделю"),
    ("Оплата прошла 15.03.2026.", "time", "15.03.2026"),
    ("Клиент вернул 3 коробки 12 марта.", "direct_object", "3 коробки"),
    ("Вася заплатил 5000.", "direct_object", "5000"),
])
def test_a_time_and_an_amount_take_no_one_elses_place(line, role, held):
    (read,) = places(line)
    assert read[role] == held
    assert "location" not in read and "topic" not in read


@pytest.mark.parametrize("line", ["Петя любит май.", "Петя ждёт вторник.", "Оля живёт в Мае."])
def test_a_word_of_the_calendar_may_still_be_a_thing(line):
    assert all(d.get("subject") for d in places(line))
    assert not any("time" in d and len(d) == 1 for d in places(line))


@pytest.mark.parametrize(("told", "asked", "said"), [
    ("Оля купила 2 билета 7 мая.", "Когда Оля купила билеты?", "Оля купила 2 билета 7 мая."),
    ("Оля купила 2 билета 7 мая.", "Что Оля купила 8 мая?", None),
    ("Врач принял Олю во вторник.", "Где врач принял Олю?", None),
    ("Завод купил 40 тонн цемента.", "Кто купил цемент?", "Завод купил 40 тонн цемента."),
    ("Вася заплатил 5000.", "Сколько заплатил Вася?", "Вася заплатил 5000."),
    ("Счёт стоит 5000.", "Сколько стоит счёт?", "Счёт стоит 5000."),
    ("ООО «Вектор» оплатило счёт № 12.", "Кто оплатил счёт?",
     "ООО «Вектор» оплатило счёт № 12."),
    ("По договору № 42-П, Смирнова оплатила счёт.", "Кто оплатил счёт?",
     "Смирнова оплатила счёт."),  # who is asked; by which contract stays with the fact
])
def test_when_and_how_many_are_answered_from_what_was_told(told, asked, said):
    assert answer(told, asked) == said


def test_two_sentences_parted_by_a_shortened_year_are_both_read():
    line = "Смирнова подписала договор № 42-П от 12.03.2026 г. Оплата прошла 15.03.2026."
    assert [realize_thought(t)[0].text for t in read_thoughts(line)] == [
        "Смирнова подписала договор № 42-П от 12.03.2026 г.", "Оплата прошла 15.03.2026."]


def test_both_things_of_one_kind_are_said():
    line = "Директор подписал договор с компанией «Омега» по договору № 42."
    assert [realize_thought(t)[0].text for t in read_thoughts(line)] == [line]


@pytest.mark.parametrize("line", [
    "Петя купил хлеб.", "Мышь боится кошку.", "Дерево сломал ветер.", "Ты рад?",
    "Покупатель перечисляет предоплату в размере 30% на счёт Поставщика."])
def test_a_line_nothing_speaks_against_is_kept(line):
    assert read_thoughts(line)


def test_a_doer_the_line_shows_to_be_something_else_is_doubted():
    from dataclasses import replace

    (thought,) = read_thoughts("Петя купил хлеб.")
    assert doubts(thought, "Петя купил хлеб.") == ()
    assert doubts(thought, "Петя купил хлеб магазин.")  # a word of the line left out
    swapped = replace(thought, dependencies=tuple(replace(d, role={
        "subject": "direct_object", "direct_object": "subject"}[d.role])
        for d in thought.dependencies))
    assert doubts(swapped, "Петю купил хлебу.")


def test_a_bare_calendar_word_that_is_the_thing_itself_is_no_time():
    assert not time_spans("Петя любит май.")


@pytest.mark.parametrize(("told", "said"), [
    (("Петя ходит в школу.", "Если идёт дождь, Петя не ходит в школу."),
     "Петя ходит в школу, но если идёт дождь, не ходит."),
    (("Петя не ходит в школу.", "Если идёт дождь, Петя ходит в школу."),
     "Петя не ходит в школу, но если идёт дождь, ходит."),
    (("Петя ходит в школу.", "Если идёт дождь, Петя ходит в школу."), "Петя ходит в школу."),
    (("Петя ходит в школу.", "Если идёт дождь, Оля не ходит в школу."), "Петя ходит в школу."),
])
def test_what_turns_an_answer_over_is_said_with_it(monkeypatch, told, said):
    monkeypatch.setenv("DEBILGI_THOUGHT_BELIEFS", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_CONDITIONS", "1")
    facts = tuple(t for line in told for r in extract_meanings(line, "e", perspective="user")
                  if r.kind == "fact" for t in r.conclusions)
    asked, = read_thoughts("Петя ходит в школу?", perspective="user")
    assert [realize_thought(t)[0].text for k, t in moves_on_records(asked, facts * 2)
            if k == "answer"] == [said]


@pytest.mark.parametrize(("line", "why"), [
    ("Оля не уверена, что завод работает.", "what someone is unsure of is no fact"),
    ("Он пришёл, чтобы кран не протёк.", "what is wanted is no fact"),
    ("Не все кошки любят воду.", "«not all» is not «all not»"),
    ("Тем не менее Петя купил хлеб.", "«не» of another word denies nothing"),
    ("Миллион раз видел эту картину.", "how often is no one who does"),
    ("Мб лежал в подвале.", "a shortened word is no one who does"),
    ("Это будет снегопад или как Грузия с Турцией.", "a likeness tells of something else"),
    ("Премию завода и армии подняли.", "what «and» joins shares a place"),
    ("Их зарплаты отдали в банк.", "«их» says whose, not what"),
    ("Успел посмотреть второй сезон.", "the thing seen is no one who sees"),
    ("В них белка знаешь сколько!", "a question inside tells nothing"),
    ("Любой рукой можно открыть дверь.", "a quality torn off its thing"),
])
def test_what_the_line_does_not_say_is_not_kept(line, why):
    for thought in read_thoughts(line, perspective="other"):
        roles = {d.role: d.argument.head.surface.casefold() for d in thought.dependencies}
        if thought.clause_kind != "statement":
            continue
        if any(d.role == "subject" and "некоторый" in {m.lemma for m in d.argument.modifiers}
               for d in thought.dependencies):
            continue  # («некоторые кошки не любят воду»: that is what «not all» does say)
        said = (thought.negated, thought.predicate.lemma, roles.get("subject"),
                roles.get("direct_object"))
        assert said not in {
            (False, "работать", "завод", None), (True, "протечь", "кран", None),
            (True, "любить", "кошки", "воду"), (True, "купить", "петя", "хлеб"),
            (False, "видеть", "раз", "картину"), (False, "видеть", "миллион", "картину"),
            (False, "лежать", "мб", None), (False, "быть", "грузия", None),
            (False, "поднять", "армии", None), (False, "отдать", "зарплаты", "их"),
            (False, "успеть", "сезон", None), (False, "знать", "ты", None)}, why
        assert roles.get("indirect_object") != "любой", why


@pytest.mark.parametrize("line", [
    "Пришло письмо.", "Вчера выпал снег.", "У Пети красивая машина.", "Петя был женат на Оле.",
    "Суд может отменить решение.", "Это была маленькая змейка.", "Геймплей очень хороший.",
    "Настало время Чака Норриса.", "Я мужик - я не плачу.", "Петя боится собак.",
    "Оля живёт в Омске, а Петя в Туле."])
def test_plain_lines_are_kept(line):
    assert read_thoughts(line, perspective="other"), line


@pytest.mark.parametrize(("told", "asked", "said"), [
    ("Он съел 3 яблока и 2 груши.", "Кто съел груши?", "Он съел 2 груши."),
    ("По накладной № 9 склад отправил товар.", "Кто отправил товар?",
     "Склад отправил товар по накладной № 9."),
    ("Артём должен Кире 700 рублей.", "Сколько Артём должен Кире?",
     "Артём должен Кире 700 рублей."),
])
def test_two_things_a_number_and_a_debt_are_read(told, asked, said):
    facts = extract_meanings(told, "e", perspective="user")
    assert facts and all(r.kind == "fact" for r in facts), told
    assert answer(told, asked) == said


def test_what_two_do_together_is_not_told_of_each():
    assert not any(len(d) == 1 and d.get("subject") in {"Петя", "Оля"}
                   for d in places("Петя и Оля поженились."))


def test_years_ago_are_one_time():
    (read,) = places("Оля купила машину 3 года назад.")
    assert read["time"] == "3 года назад" and "manner" not in read


def test_what_two_did_is_held_of_each():
    assert [d["subject"] for d in places("Мама и папа купили торт.")] == ["мама", "папа"]


def test_a_condition_of_one_sentence_says_nothing_of_another(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONDITIONS", "1")
    facts = {t.predicate.lemma: {d.role for d in t.dependencies} for r in extract_meanings(
        "Петя любит чай. Если идёт дождь, Оля сидит дома.", "e", perspective="user")
        if r.kind == "fact" for t in r.conclusions}
    assert facts["любить"] == {"subject", "direct_object"}
    assert "condition" in facts.get("сидеть", {"condition"})


def test_the_speakers_own_words_are_checked_as_they_were_said():
    (kept,) = read_thoughts("Я живу в Казани.", perspective="user")
    assert next(d for d in kept.dependencies if d.role == "subject").argument.head.lemma == "ты"


@pytest.mark.parametrize("line", [
    "Деньги скоро кончатся раньше, чем зима.",  # one is only likened to the other
    "Либо Петя спит, либо Оля поёт.",           # one of the two, no one says which
    "Спасибо, товарищ майор.",                  # someone is called, nothing is told of them
    "Оля копали колодец.",                      # the doing is of many, the doer is one
    "Подожди, Петя.",                           # asked to do, not told
])
def test_no_fact_is_made_of_what_the_line_does_not_tell(line, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")  # (there it may be a guess)
    monkeypatch.setenv("DEBILGI_THOUGHT_ASKING", "0")  # (there it is told on a condition)
    assert not [r for r in extract_meanings(line, "e", perspective="user") if r.kind == "fact"]
