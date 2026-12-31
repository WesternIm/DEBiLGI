"""«На сколько Нура длиннее Талгара?»: nobody told it; each is asked of apart, then reckoned."""

from debilgi.reckoning import twice

LINES = ("Длина Нуры 978 километров.", "Река Талгар имеет длину 117 километров.")


def _read(told):
    def read(question):
        return next(((piece, 0.8) for name, piece in told.items() if name in question), None)
    return read


def test_two_answers_are_taken_from_one_another():
    read = _read({"Нура": "978 километров", "Талгар": "117 километров"})
    assert twice.answered("На сколько Нура длиннее Талгара?", LINES, read) == ("861 километр", 0.8)
    said, _ = twice.answered("Во сколько раз Нура длиннее Талгара?", LINES, read)
    assert said == "примерно 8,4 раза"


def test_it_keeps_silent_where_the_halves_do_not_hold():
    read = _read({"Нура": "978 километров", "Талгар": "117 километров"})
    assert twice.answered("На сколько Талгар длиннее Нуры?", LINES, read) is None  # not the longer
    assert twice.answered("На сколько Нура глубже Талгара?", LINES, read) is None  # no depth told
    assert twice.answered("На сколько процентов выросла цена?", LINES, read) is None
    alone = _read({"Нура": "978 километров"})
    assert twice.answered("На сколько Нура длиннее Талгара?", LINES, alone) is None


def test_a_measure_of_two_words_stays_whole():
    read = _read({"Нуры": "114 квадратных километров", "Талгара": "20 квадратных километров"})
    assert twice.answered("На сколько площадь Нуры больше площади Талгара?", (), read)[0] == (
        "94 квадратных километра")


def test_a_unit_of_signs_is_kept_and_the_year_stays_with_its_name():
    from debilgi.reckoning import twice

    told = {"2019": "74,03 ± 1,42 (км/с)/Мпк", "2018": "67,4 ± 0,5 (км/с)/Мпк"}
    read = lambda half: next((v, .8) for k, v in told.items() if k in half)  # noqa: E731
    got = twice.answered("На сколько значение Нортона в 2019 году больше значения Веги в 2018 году?",
                         ["Нортон получил значение 74,03."], read)
    assert got == ("6,63 (км/с)/Мпк", .8)
    assert twice.with_its_unit("67,4 ± 0,5", "Вышло 67,4 ± 0,5 (км/с)/Мпк.") == "67,4 ± 0,5 (км/с)/Мпк"
    assert twice.with_its_unit("67,4", "Вышло 67,4 метра.") == "67,4"
