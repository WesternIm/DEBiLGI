"""What a doing leaves behind it, learnt from told cases; «он» named before; «ещё 2»."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import aftermath
from debilgi.language.semantic_graph import moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def ears(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def answer(story, question):
    facts = tuple(t for s in story.split("|") for t in read_thoughts(s, perspective="other"))
    kind, thought = moves_on_records(read_thoughts(question, perspective="other")[0], facts,
                                     single=frozenset())[0]
    return kind, " ".join(filter(None, (
        "не" if thought.negated else "", *(
            f"{d.argument.preposition or ''} {d.argument.head.surface}".strip().casefold()
            for d in sorted(thought.dependencies, key=lambda d: d.role != "subject")))))


@pytest.mark.parametrize("story, question, said", [
    ("Мария пошла в сад.", "Где Мария?", "мария в саду"),
    ("Мария в саду.|Мария пошла в школу.", "Где Мария?", "мария в школе"),
    ("Мария пошла в школу.|Мария в саду.", "Где Мария?", "мария в саду"),
    ("Лена положила зонт в шкаф.", "Где зонт?", "зонт в шкафу"),
    ("Лена взяла зонт.", "Где зонт?", "зонт у лены"),
    ("Лена взяла зонт.|Лена отдала зонт Диме.", "У кого зонт?", "зонт у димы"),
])
def test_a_thing_is_where_the_last_doing_left_it(story, question, said):
    assert answer(story, question) == ("answer", said)


@pytest.mark.parametrize("story, question", [
    ("Денис постучал в окно.", "Где Денис?"),  # said alike, and leaves him nowhere
    ("Денис дома.|Денис ушёл.", "Где Денис?"),
    ("Лена взяла зонт.|Лена потеряла зонт.", "У кого зонт?"),
    ("Денис не пошёл в сад.", "Где Денис?"),
    ("Денис пойдёт в сад.", "Где Денис?"),
])
def test_what_is_not_left_is_not_told(story, question):
    assert answer(story, question)[0] == "unknown"


def test_a_way_of_telling_that_always_goes_one_way_speaks_for_a_new_doing():
    kind, said = answer("Лена сунула зонт в шкаф.", "Где зонт?")
    assert (kind, said) == ("guess", "зонт в шкафу")


def test_with_no_lesson_nothing_follows(monkeypatch, tmp_path):
    monkeypatch.setenv(aftermath.ENV_LESSON, str(tmp_path / "none.txt"))
    assert answer("Мария пошла в сад.", "Где Мария?")[0] == "unknown"


def test_another_lesson_teaches_another_thing(monkeypatch, tmp_path):
    """Nothing about places is built in: taught that one who left is gone, it says so."""
    path = tmp_path / "lesson.txt"
    path.write_text("Петя дома. Петя поел.|Петя не дома.\n", encoding="utf-8")
    monkeypatch.setenv(aftermath.ENV_LESSON, str(path))
    assert answer("Лена дома.|Лена поела.", "Где Лена?")[0] == "unknown"
    assert answer("Мария пошла в сад.", "Где Мария?")[0] == "unknown"


def test_a_number_with_a_mark_after_it_is_not_so_many_of_those():
    assert read_thoughts("Красная пульпа составляет 80 %.", perspective="other") == ()
    assert read_thoughts("Оля нашла 80.", perspective="other")


def test_who_goes_somewhere_is_no_place():
    told = read_thoughts("Мария пошла в школу, а потом она пошла в сад.", perspective="other")
    assert [d.argument.head.lemma for t in told for d in t.dependencies
            if d.role == "subject"] == ["мария", "мария"]


def test_so_many_more_are_of_what_was_counted():
    kind, said = answer("У Оли было 3 яблока.|Оля нашла ещё 2.", "Сколько яблок стало у Оли?")
    assert kind == "answer"
    from debilgi.reckoning.asked import lesson, told_in

    known = lesson()
    story, asked = told_in("У Оли было 3 яблока. Оля взяла ещё пять.",
                           "Сколько яблок стало у Оли?", known.numbers)
    assert known.stories.answer(story, asked) == 8


@pytest.mark.parametrize("story, question, said", [
    ("Все синие добрые.|Боб синий.", "Боб добрый?", "боб добрый"),
    ("Барсик — кошка.|Кошки это млекопитающие.|Млекопитающие это животные.",
     "Барсик животное?", "барсик животное"),
])
def test_what_is_so_of_all_such_is_so_of_one(story, question, said):
    assert answer(story, question) == ("answer", said)


def test_an_answer_beside_the_question_is_none():
    assert answer("Олег умный.", "Олег врач?")[0] != "answer"
