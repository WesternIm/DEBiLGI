"""Those who know little by themselves are heard beside the others (``language/voices.py``)."""

from debilgi.language import learnt_reader, voices, whole_piece


def test_each_says_what_it_knows_of_a_piece():
    asked = voices.Asked(learnt_reader.seen("В каком городе жил Петров?"),
                         [learnt_reader.seen("Петров жил в Туле.")], frozenset({"каком"}))
    assert asked.sort == "город" and asked.names == [True]
    said = voices.signs(asked, 0, "Туле")
    kinds = {one[0] for one in said}
    assert {"k", "h"} <= kinds
    assert said != voices.signs(asked, 0, "три недели")


def test_a_sign_is_heard_alone_and_beside_the_others():
    told = list(voices.company(["k|yes", "h|no|1"], ["v|3", "beside|far|2", "a|b|c|d"]))
    assert "k|yes" in told and "k|yes&v|3" in told and "h|no|1&k|yes" in told
    assert not any("far" in one or "a|b|c|d" in one for one in told)


def test_the_voices_only_choose_among_the_best():
    here, there_, far = (0, 0, 5), (0, 6, 9), (0, 10, 12)
    marks = {here: 1.0, there_: 0.8, far: -5.0}
    worth = {there_: 1.0, far: 100.0}
    told = whole_piece.heard(marks, lambda piece: worth.get(piece, 0.0))
    assert max(told, key=told.get) == there_
    assert told[there_] == 1.0 and told[far] == -5.0
    assert whole_piece.heard({}, lambda piece: 1.0) == {}


def test_off_nobody_new_is_asked(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_NETWORK", raising=False)
    monkeypatch.setattr(whole_piece, "with_the_voices", lambda *_: 1 / 0)
    lines = [learnt_reader.seen("Мост построили в 1901 году.")]
    book = learnt_reader.book()
    tried = whole_piece.cut(learnt_reader.seen("Когда построили мост?"), lines, [1.0],
                            book.readers, book.edge, [])
    assert whole_piece.chosen(tried, book) is not None


def test_on_all_are_heard_at_once(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_BOARD", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_NETWORK", "1")
    lines = [learnt_reader.seen("Мост построили в 1901 году рабочие из Тулы.")]
    book = learnt_reader.book()
    tried = whole_piece.cut(learnt_reader.seen("Когда построили мост?"), lines, [1.0],
                            book.readers, book.edge, [])
    assert voices.worth()
    (at, a, b), trust = whole_piece.chosen(tried, book)
    assert at == 0 and "1901" in lines[0].text[a:b] and trust > 0


def test_he_is_less_sure_where_no_answer_is(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_BOARD", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_NETWORK", "1")
    from debilgi.language import thought_board

    asked = "Когда построили мост?"
    there = thought_board.look(asked, ["Мост построили в 1901 году. Река тут широкая."], alone=True)
    gone = thought_board.look(asked, ["Мост построили из камня. Река тут широкая."], alone=True)
    assert "1901" in there.text and there.trust > 0.5
    assert gone is None or gone.trust < there.trust - 0.2
