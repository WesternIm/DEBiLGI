"""A long line is read within the time there is: not all of it perhaps, but never thrown away."""

from debilgi.language import reading_budget as budget
from debilgi.language.morphology import DEFAULT_MORPHOLOGY


def test_a_measured_line_is_let_in_and_noise_is_not():
    line = ("По данным команды, постоянная Хаббла равна 73,04 ± 1,04 (км/с)/Мпк, "
            "а по реликтовому излучению 67,4 ± 0,5 (км/с)/Мпк.")
    assert budget.allowance(line) > 0
    assert budget.allowance("±=/(" * 60) == 0


def test_a_word_is_worked_out_once_for_a_message():
    alone = DEFAULT_MORPHOLOGY.parse_word("стали")
    with budget.reading(budget.Budget.start("Стали купили много.")):
        assert DEFAULT_MORPHOLOGY.parse_word("стали") == alone
        assert DEFAULT_MORPHOLOGY.parse_word("стали") is DEFAULT_MORPHOLOGY.parse_word("стали")
    assert budget.words() is None


def test_what_can_be_left_out_does_not_take_all_the_time():
    with budget.reading(budget.Budget.start("Кот спит.")):
        with budget.if_there_is_time("Кот спит."):
            raise budget.Unread
        with budget.if_there_is_time("кот спит"):
            assert budget.running().exhausted()  # (known to be too long: not tried again)
        budget.check()  # the message itself still has its time


def test_first_letters_of_a_name_end_no_sentence():
    from debilgi.language.generative_planner import proposition_sentences

    assert proposition_sentences(
        "Проект предложил В. П. Мишин. Он родился в г. Фрунзе. Это было в 1980 г. Потом он уехал."
    ) == ("Проект предложил В. П. Мишин.", "Он родился в г. Фрунзе.", "Это было в 1980 г.",
          "Потом он уехал.")
