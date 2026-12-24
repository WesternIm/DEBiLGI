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
    ("Лена взяла зонт.|Лена пошла в парк.|Лена оставила зонт в парке.|Лена пошла домой.",
     "Где зонт?", "зонт в парке"),
    ("Денис взял мяч.|Денис пошёл в сад.", "Где мяч?", "мяч в саду"),
    ("Денис взял мяч.|Денис пошёл в сад.", "У кого мяч?", "мяч у дениса"),
    ("Денис взял мяч.|Денис пошёл в сад.|Денис пошёл в школу.", "Где мяч?", "мяч в школе"),
    ("Лена поставила чашку на стол.", "Где чашка?", "чашка на столе"),
    ("Лена взяла книгу.|Лена в саду.", "Где книга?", "книга в саду"),
    ("Лена взяла зонт.|Лена зашла в вагон.|Лена вышла из вагона.", "Где зонт?", "зонт у лены"),
    ("Лена в комнате.|Лена подошла к окну.", "Где Лена?", "лена в комнате"),
    ("Денис в пещере.|Денис пошёл к озеру.", "Где Денис?", "денис у озера"),
    ("Лена поехала к тёте.|Лена приехала к врачу.", "Где Лена?", "лена у врача"),
])
def test_a_thing_is_where_the_last_doing_left_it(story, question, said):
    assert answer(story, question) == ("answer", said)


@pytest.mark.parametrize("story, question", [
    ("Денис постучал в окно.", "Где Денис?"),  # said alike, and leaves him nowhere
    ("Денис дома.|Денис ушёл.", "Где Денис?"),
    ("Лена взяла зонт.|Лена потеряла зонт.", "У кого зонт?"),
    ("Лена взяла зонт.|Лена оставила зонт в парке.", "У кого зонт?"),
    ("Лена повернулась к двери.", "Где Лена?"),
    ("Денис не пошёл в сад.", "Где Денис?"),
    ("Денис пойдёт в сад.", "Где Денис?"),
])
def test_what_is_not_left_is_not_told(story, question):
    assert answer(story, question)[0] == "unknown"


def test_a_way_of_telling_that_always_goes_one_way_speaks_for_a_new_doing():
    kind, said = answer("Лена сунула зонт в шкаф.", "Где зонт?")
    assert (kind, said) == ("guess", "зонт в шкафу")


@pytest.mark.parametrize("story, question, said", [
    # what «продать» leaves was never told, so whose it is is no more sure
    ("Лена взяла зонт.|Лена продала зонт.", "У кого зонт?", "зонт у лены"),
    ("Зонт у Лены.|Лена продала зонт.", "У кого зонт?", "зонт у лены"),
    # it was with her there, and there she may have lost it
    ("Лена взяла зонт.|Лена пошла в парк.|Лена потеряла зонт.|Лена пошла домой.", "Где зонт?",
     "зонт в парке"),
])
def test_what_may_be_no_more_is_only_a_guess(story, question, said):
    assert answer(story, question) == ("guess", said)


def test_a_doing_known_to_leave_nothing_keeps_what_was():
    assert answer("Лена взяла книгу.|Лена прочитала книгу.", "У кого книга?") == (
        "answer", "книга у лены")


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


@pytest.mark.parametrize("preposition, word, said", [
    ("в", "дворе", "во"), ("в", "саду", "в"), ("в", "снегу", "в"), ("в", "Франции", "во"),
    ("с", "стола", "со"), ("с", "сада", "с"), ("к", "мне", "ко"), ("о", "облаке", "об"),
])
def test_a_small_word_before_a_cluster(preposition, word, said):
    from debilgi.language.productive_nlg import preposition_allomorph

    assert preposition_allomorph(preposition, word) == said


def test_what_is_of_a_quality_is_of_its_kind():
    told = "Все сосны — хвойные.|Все хвойные — деревья.|Кедр — сосна."
    assert answer(told, "Кедр — дерево?") == ("answer", "кедр дерево")

def test_a_name_of_one_form_is_the_one_who_does():
    (told,) = read_thoughts("Дарси притянула сына к себе.", perspective="other")
    assert {d.role: d.argument.head.surface for d in told.dependencies}["subject"] == "Дарси"


def test_where_a_doing_ends_it_only_at_times_nothing_is_known_any_more():
    assert answer("Лена дома.|Лена пошла к двери.", "Лена дома?")[0] == "unknown"
    assert answer("Лена дома.|Лена ушла.", "Лена дома?") == ("answer", "не лена дома")


def test_what_is_ones_own_is_only_maybe_where_one_is():
    assert answer("У Лены кот.|Лена в школе.", "Где кот?") == ("guess", "кот в школе")


@pytest.mark.parametrize("line, one, what", [
    ("Глеб человек.", "глеб", "человек"), ("Кит рыба?", "кит", "рыба"),
    ("Алая — роза.", "алая", "роза"),
    ("Алая растение?", "алая", "растение"),
])
def test_who_someone_is_is_heard(line, one, what):
    (told,) = read_thoughts(line, perspective="other")
    assert {d.role: d.argument.head.lemma for d in told.dependencies} == {
        "subject": one, "predicate_complement": what}


@pytest.mark.parametrize("line", ["Рота солдат.", "Алая роза.", "Красная машина."])
def test_a_thing_and_what_it_is_of_or_like_tell_nothing(line):
    assert read_thoughts(line, perspective="other") == ()


def test_of_two_forms_of_a_word_the_one_heard_is_said():
    from debilgi.language.productive_nlg import realize_thought

    (told,) = read_thoughts("Все цветы — растения.", perspective="other")
    assert "Все цветы растения." in {one.text for one in realize_thought(told)}


def test_a_new_doing_goes_the_way_of_those_people_use_most_like_it(monkeypatch, tmp_path):
    import numpy as np

    from debilgi.language.heard_forms import Company, company_path

    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    assert answer("Лена поехала в парк.", "Где Лена?")[0] == "unknown"  # with no such book
    words = ("поехала", "уехала", "пошла", "посмотрела", "подумала", "поверила")
    Company(("в",), np.ones(4), np.ones((4, 2)), words, np.array(
        [[1, 0], [.9, .1], [.9, .2], [0, 1], [.1, 1], [0, 1]], dtype=np.float32)).save(
            company_path())
    assert answer("Лена поехала в парк.", "Где Лена?") == ("guess", "лена в парке")
    assert answer("Лена подумала о парке.", "Где Лена?")[0] == "unknown"
    assert answer("Лена посмотрела в парк.", "Где Лена?")[0] == "unknown"


def test_the_form_heard_is_said_of_what_someone_has():
    assert answer("Лена взяла цветы.", "У кого цветы?") == ("answer", "цветы у лены")


@pytest.mark.parametrize(("story", "asked", "said"), [
    ("Ключ лежит в ящике.", "Где ключ?", ("answer", "ключ в ящике")),
    ("Велосипед стоит в гараже.", "Где велосипед?", ("answer", "велосипед в гараже")),
])
def test_where_a_thing_lies_there_it_is(story, asked, said):
    assert answer(story, asked) == said


@pytest.mark.parametrize("story", ["Ключ лежал в ящике.", "Дима верит в чудо."])
def test_where_it_lay_once_it_need_not_be_now(story):
    assert answer(story, "Где ключ?" if "Ключ" in story else "Где Дима?")[0] == "unknown"


def test_a_plural_of_two_words_is_of_the_one_someone_is_told_to_be():
    assert answer("Все вороны чёрные. Карл — ворон.", "Карл чёрный?") == ("answer", "карл чёрный")
    assert answer("Все вороны чёрные. Карл — ворона.", "Карл чёрный?")[0] == "answer"


@pytest.mark.parametrize("story, said", [
    ("Лена взяла книгу.|Лена пошла в парк.|Лена оставила книгу.|Лена пошла в школу.",
     "книга в парке"),
    ("Лена взяла книгу.|Лена пришла домой.|Лена забыла книгу.|Лена пошла в школу.",
     "книга дома"),
    ("Лена взяла книгу.|Лена зашла в кафе.|Лена оставила книгу.|Лена вышла из кафе.",
     "книга в кафе"),
])
def test_where_a_doing_was_done_is_where_its_doer_was(story, said):
    assert answer(story, "Где книга?") == ("guess", said)
    assert answer(story, "У кого книга?")[0] == "unknown"


def test_what_was_put_somewhere_goes_no_further_with_one():
    story = "Лена взяла чашку.|Лена пошла в сад.|Лена поставила чашку.|Лена пошла в парк."
    assert answer(story, "Где чашка?")[0] == "unknown"
    assert answer(story.replace("поставила", "увидела"), "Где Лена?") == (
        "answer", "лена в парке")


@pytest.mark.parametrize("line, gender", [
    ("Мурка серая.", "feminine"), ("Мурка кошка.", "feminine"), ("Мурка уснула.", "feminine"),
    ("Мурка серый.", "masculine"), ("Мурка врач.", "masculine"),
])
def test_what_agrees_with_an_unknown_name_tells_its_gender(line, gender):
    (thought,) = read_thoughts(line, perspective="other")
    of = next(d.argument.head for d in thought.dependencies if d.role == "subject")
    assert dict(of.features)["gender"] == gender
