"""One board: everyone puts what they found, and what they agree on is trusted as it was counted."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import learnt_reader as lr
from debilgi.language import thought_board as tb

LINE = "Купец Ерофей Лапшин построил мельницу в 1874 году."
TRUST = {"rules": (5, 10), "beside": (2, 10), "beside+rules": (9, 10), "beside!": (6, 10)}


def at(piece):
    return LINE.index(piece), LINE.index(piece) + len(piece)


def test_those_who_agree_are_trusted_more_than_one_who_does_not():
    found = tb.settle([tb.Offer("rules", 0, at("Ерофей Лапшин")), tb.Offer("parts", 0, at("1874")),
                       tb.Offer("beside", 0, at("Лапшин"), 0.3)], [LINE], TRUST)
    assert (found.text, found.by) == ("Ерофей Лапшин", ("beside", "rules"))
    assert found.trust == pytest.approx(10 / 12)


def test_the_same_words_in_another_line_are_no_agreement():
    offers = [tb.Offer("rules", 0, at("Лапшин")), tb.Offer("beside", 1, at("Лапшин"))]
    assert [len(group) for group in tb.agreed(offers)] == [1, 1]


def test_an_agreement_never_counted_is_worth_its_best_known_part():
    assert tb.trusted("beside!+new", TRUST) == pytest.approx(7 / 12)
    assert tb.trusted("new", TRUST) == 0.0
    assert tb.settle([], [LINE], TRUST) is None


def taught():
    """Who and when, taught by a few lines about others."""
    names = ("Иван", "Пётр", "Семён", "Глеб", "Фёдор", "Матвей")
    some = []
    for i, name in enumerate(names):
        told = f"{name} открыл лавку в {1801 + 7 * i} году."
        line = lr.seen(told)
        some += [(lr.seen("Кто открыл лавку?"), [line], {(0, 0)}),
                 (lr.seen("Когда открыли лавку?"), [line], {(0, 4)})]
    readers = {}
    for eyes in lr.EYES:
        one = lr.Taught(eyes)
        for _ in range(4):
            for example in some:
                one.see(*example)
        readers[eyes] = one.done()
    asks = lr.asking([q for q, _, _ in some], [ls[0] for _, ls, _ in some])
    return lr.Book(readers, lr.taught_edge([(question, lines[0], {n for _, n in answer})
                                            for question, lines, answer in some], asks),
                   {"beside+parts": (9, 10)}, {}, asks)


def test_what_was_taught_holds_for_words_never_seen(tmp_path):
    told = "Захар открыл школу в 1911 году."
    book = taught()
    book.write(tmp_path / "book.json.gz")
    for one in (book, lr._read(tmp_path / "book.json.gz")):
        for question, piece in (("Кто открыл школу?", "Захар"), ("Когда открыли школу?", "1911")):
            assert {told[a:b] for _, _, (a, b), _ in one.offers(question, [told])} == {piece}
        assert one.wants_a_piece("Кто открыл школу?")
        assert not one.wants_a_piece("Захар открыл школу?")


@pytest.mark.parametrize("told, question, silent", [
    ("Вася ел суп.", "Кто ел кашу в театре?", True),  # a short line has said all it says
    ("Вася ел суп.", "Сколько стоит билет в театр?", True),  # it was not told of
])
def test_nothing_is_found_where_nothing_was_told(monkeypatch, told, question, silent):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    assert (tb.look(question, [told]) is None) is silent


def test_without_the_book_the_board_is_empty(monkeypatch):
    monkeypatch.setattr(lr, "book", lambda: None)
    assert tb.look("Кто построил мельницу?", [LINE]) is None


def test_what_was_told_long_ago_is_looked_through_as_well():
    from debilgi.language import pointed

    talk = [LINE, *(f"Сегодня за окном шёл дождь номер {n}." for n in range(400))]
    lines = pointed.lines_of(talk, "Кто построил мельницу?")
    assert lines[0] == LINE and len(lines) <= pointed._MOST + 1
    assert pointed.lines_of(talk[:pointed._MOST], "Кто построил мельницу?") == talk[:pointed._MOST]


@pytest.mark.parametrize("question, said, sure", [
    ("Кто построил мельницу?", "Глеб", True),
    ("Кто возвёл мельницу в саду?", "Глеб", False),  # the same event by who and what is in it
    ("Кто построил мост?", None, False),
])
def test_memory_has_a_voice_of_its_own(monkeypatch, question, said, sure):
    from debilgi.language.semantic_graph import read_thoughts

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    told = ["Глеб построил мельницу в саду.", "Рома купил хлеб."]
    thoughts = [t for line in told for t in read_thoughts(line, perspective="user")]
    found = tb.remembered(question, told, thoughts, frozenset({"кто"}))
    if said is None:
        assert found is None
    else:
        assert told[found.line][slice(*found.span)] == said and found.sure is sure


def test_a_piece_that_opened_its_line_is_small_inside_ours_and_a_name_is_not():
    from debilgi.language.thought_board import Found

    def inside(line, text):
        return Found(0, line, text, 0.9, ("rules",)).inside

    assert inside("В 1943 году решение отменили.", "В 1943 году") == "в 1943 году"
    assert inside("Мария открыла дверь.", "Мария") == "Мария"
    assert inside("Открыли её в Москве.", "в Москве") == "в Москве"


def test_a_word_of_a_row_stands_beside_what_ends_the_row():
    from debilgi.language import learnt_reader

    row = learnt_reader.seen("Хлеб, молоко или сыр?").low
    assert [learnt_reader._beside(row, i, 1) for i, w in enumerate(row) if w.isalpha()] == [
        "или", "или", "сыр", "?"]


def test_a_piece_is_cut_by_what_is_asked():
    # (lines of open articles of Wikipedia; the same line, two questions)
    line = lr.seen("Пётр Ильич родился 7 мая 1840 года в посёлке Воткинск.")
    when, where = lr.seen("Когда родился Пётр Ильич?"), lr.seen("В каком году родился Пётр Ильич?")
    asks = frozenset({"когда", "каком"})
    day, year = {3, 4, 5, 6}, {5, 6}
    edge = lr.taught_edge([(when, line, day), (where, line, year)] * 6, asks)

    def cut(question):
        return line.text[slice(*edge.grown(line, 5, question))]

    assert cut(when) == "7 мая 1840 года" and cut(where) == "1840 года"


def test_a_question_people_answer_at_length_gets_what_was_told_next():
    # (an open article of Wikipedia on the telescope named after Hubble)
    line = "Зеркало телескопа отшлифовали неправильно по краям."
    after = "Краям зеркала придали слишком плоскую форму."
    asks = frozenset({"почему", "когда"})
    some = [(lr.seen("Почему так?"), None, set(range(9)))] * 20 + [
        (lr.seen("Когда так?"), None, {1, 2})] * 80
    usual = lr.usual_length(some, asks)
    book = lr.Book({}, lr.Edge(asks=asks), asks=asks, usual=usual)
    assert book.asks_for_more("Почему снимки были нечёткими?")
    assert not book.asks_for_more("Когда запустили телескоп?")
    assert tb.goes_on(line, [f"{line} {after}"]) == after
    assert tb.goes_on(line, [f"{line} Запуск стоил дорого."]) == ""
    assert tb.goes_on(line, [line]) == ""


def test_a_question_of_one_thing_is_looked_for_too():
    # (an open article of Wikipedia)
    from debilgi.language import pointed

    line = "Неф — вытянутое помещение, часть интерьера, ограниченное рядом колонн."
    assert pointed.marks("Что такое неф?", [line]) == []
    assert pointed.marks("Что такое неф?", [line], least=1) == [1.0]
    assert pointed.marks("Что такое апсида?", [line], least=1) == []


def test_what_another_word_explains_does_not_ask():
    asks = lr.asking([lr.seen(q) for q in (
        "Когда родился Пётр?", "Где родился Иван?", "Когда родился Олег?", "Где вырос Иван?",
        "Когда приехал Олег?", "Где живёт Анна?")] * 2, [lr.seen("Пётр приехал в город.")] * 40)
    assert {"когда", "где"} <= asks and "родился" not in asks


def test_a_mark_on_a_letter_may_be_left_off():
    assert lr.near("черный", "чёрный") and lr.near("cafe", "café")
    assert not lr.near("черный", "красный")


def test_words_that_ask_are_known_with_dots_and_without():
    from debilgi.language import learnt_reader

    book = learnt_reader.book()
    assert book.wants_a_piece("В чём заключается главный изъян?")
    assert book.edge.asked(learnt_reader.seen("В чём дело?")) == ("чем", "дело")
