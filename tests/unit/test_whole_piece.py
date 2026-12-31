"""A second look: each piece is tried on the question whole (lines of open articles)."""

from debilgi.language import learnt_reader as lr
from debilgi.language import thought_board as tb
from debilgi.language import whole_piece as wp

LINE = "Здание из белого и красного кирпича в стиле модерн построено в 1908 году."


def _tried(question, *pieces):
    line = lr.seen(LINE)
    at = {(0, LINE.index(p), LINE.index(p) + len(p)): {"beside": -float(n)}
          for n, p in enumerate(pieces)}
    return wp.Tried(lr.seen(question), [line], [1.0], at)


def test_a_piece_is_seen_whole():
    asks = frozenset({"когда", "каком"})
    tried = _tried("Когда построено здание?", "в 1908 году", "в стиле модерн")
    year, style = wp.rays(tried, asks).values()
    assert "когда|numbers|1" in year and "когда|numbers|0" in style
    assert "beside|0" in year and "beside|1" in style
    assert "когда|after|." in year and "когда|before|кирпича" in style


def test_what_was_learnt_of_a_piece_can_outweigh_the_first_shot():
    book = lr.Book({}, lr.Edge(), asks=frozenset({"когда"}))
    tried = _tried("Когда построено здание?", "в стиле модерн", "в 1908 году")
    book.whole, book.whole_trust = {"beside|0": 1.0}, [(0.0, 0.3), (0.6, 0.8)]
    (_, a, b), trust = wp.chosen(tried, book)
    assert LINE[a:b] == "в стиле модерн" and trust == 0.8
    book.whole = {"beside|0": 1.0, "когда|numbers|1": 1.2}
    (_, a, b), trust = wp.chosen(tried, book)
    assert LINE[a:b] == "в 1908 году" and trust == 0.3


def test_the_book_there_is_answers_by_it():
    # (an open article of Wikipedia)
    line = "Альбом дуэта Angus & Julia Stone вышел 15 сентября 2017 года в Австралии на лейбле EMI."
    found = tb.look("В какой стране вышел альбом?", [line], alone=True)
    assert found is not None and found.by == ("whole",) and "в Австралии" in found.text and "вышел" not in found.text


def test_a_word_asked_for_is_found_by_the_one_said_for_it():
    # (open articles of Wikipedia; which word goes for which was counted, ``books/said_for.ru.json``)
    from debilgi.language import pointed

    lines = ["Население города составляет 12 тысяч человек.", "Город стоит на правом берегу реки."]
    marks = pointed.marks("Какова численность жителей?", lines)
    assert marks and marks[0] > marks[1]


def test_where_the_answer_is_not_told_it_is_less_sure():
    """The line that answers is taken out of a text of people (XQuAD)."""
    from debilgi.language import thought_board as board

    told = [
        "Большую часть своей жизни он прожил в ряде нью-йоркских отелей, до выхода на пенсию.",
        "Тесла умер 7 января 1943 года.",
        "С 1990-х годов к Тесле возродился общественный интерес."]
    said = ("После его смерти его работа была предана относительному забвению, но в 1960 году на "
            "Генеральной конференции по мерам и весам единицу плотности магнитного потока назвали "
            "теслой в его честь.")
    asked = "Что назвали теслой в его честь?"
    found = board.look(asked, [*told, said], alone=True)
    assert "единицу плотности магнитного потока" in found.inside and found.trust >= board.MAYBE
    without = board.look(asked, told, alone=True)
    assert without is None or without.trust < board.MAYBE


def test_a_piece_is_also_cut_as_a_branch():
    from debilgi.language import whole_piece
    from debilgi.language.learnt_reader import seen

    line = seen("Мост построили рабочие старого завода (Омск) весной.")
    onto = whole_piece.tied(line.text, line.spans)
    a, b = whole_piece._branch(line, onto, line.low.index("рабочие"))
    assert line.text[a:b].startswith("рабочие старого завода")
    assert whole_piece.tied("", ()) == {}


def test_pieces_that_give_one_answer_stand_up_for_each_other():
    marks = {(0, 0, 10): 2.0, (0, 2, 10): 1.9, (0, 0, 9): 1.9, (1, 0, 10): 0.0}
    tried = wp.Tried(None, (), (1.0, 1.0), {}, {})
    together = wp.there(marks, (0, 0, 10), tried)
    apart = wp.there({(0, 0, 10): 2.0, (0, 20, 30): 1.9, (0, 40, 50): 1.9, (1, 0, 10): 0.0},
                              (0, 0, 10), tried)
    assert together["sure"] == apart["sure"]
    assert together["one"] > 0.8 > apart["one"]
    assert together["against"] > apart["against"]


def test_two_who_agree_are_heard_together_and_nobody_else_wins_by_it():
    from types import SimpleNamespace

    from debilgi.language.whole_piece import heard_together, weighed

    here, there_, far = (0, 0, 5), (0, 6, 9), (0, 10, 12)
    seen_ = {here: {"beside|0": 1.0, "v|3": 1.0}, there_: {"beside|1": 1.0, "v|0": 1.0},
             far: {"line|3": 1.0}}
    assert list(heard_together(seen_[here])) == ["beside|0&v|3"]
    assert not list(heard_together({"beside|0": 1.0, "parts|1": 1.0}))  # (both are readers)
    alone = SimpleNamespace(whole={"beside|1": 1.0, "beside|0": 0.5, "line|3": -5.0}, both={})
    marks = weighed(seen_, alone)
    assert max(marks, key=marks.get) == there_
    both = SimpleNamespace(whole=alone.whole, both={"beside|0&v|3": -0.2, "beside|1&v|0": -2.0})
    marks = weighed(seen_, both)
    assert max(marks, key=marks.get) == here
    assert marks[here] == 1.0  # how good the best one is stays as it was
    assert marks[far] == -5.0
