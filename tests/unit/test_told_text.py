"""A told text: the words said stay with who said them, and no one is «ты» who is not named so."""

import pytest

from debilgi.language import told_text


@pytest.fixture(autouse=True)
def thinking(monkeypatch):
    import os

    from debilgi.config import apply_thought_profile

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    kept = dict(os.environ)
    apply_thought_profile()
    yield
    os.environ.clear()  # (the switches turned on here are not left for the tests after)
    os.environ.update(kept)


def test_words_said_stay_with_who_said_them():
    told = told_text.again(told_text.read(
        "Сестра вернулась домой и сказала: «Дверь, откройся! Скорее!» Дверь открылась."))
    assert told == [
        "Сестра вернулась домой. Сестра сказала: «Дверь, откройся! Скорее!»", "Дверь открылась."]


def test_a_doing_with_no_one_named_is_of_the_one_told_of():
    told = told_text.again(told_text.read("Охотник пришёл к реке. Увидел лодку и обрадовался."))
    assert "ты" not in " ".join(told).casefold().split()
    assert "Охотник увидел лодку" in told[1]


def test_what_is_not_understood_is_owned_up_to():
    assert told_text.again((told_text.Told("Бр-р-р…", ()),)) == ["[не понял]"]


@pytest.mark.parametrize(("line", "said"), [
    ("Она плакала, потому что мячик упал в колодец.",
     "Она плакала, потому что мячик упал в колодец."),
    ("Пока он спал, коза собрала камни.", "Пока он спал, коза собрала камни."),
    ("Он упал, так что все засмеялись.", "Он упал, так что все засмеялись."),
    ("Она пошла домой, а волк спал.", "Она пошла домой. Волк спал."),
])
def test_what_ties_two_doings_is_kept_as_it_was_said(line, said):
    assert told_text.again(told_text.read(line, [line])) == [said]


@pytest.mark.parametrize(("words", "asked"), [
    ("потому что", "почему"), ("так как", "почему"), ("поскольку", "почему"),
    ("чтобы", "зачем"), ("когда", "когда"), ("так что", None),
])
def test_what_a_tie_answers_is_learnt(words, asked):
    assert told_text.answers(words) == asked


def test_a_talk_line_by_line_is_told_with_who_speaks():
    told = told_text.again(told_text.read(
        "Лодочник пришёл к сапожнику, а навстречу ему сосед:\n\n"
        "— Лодочник, продай лодку!\n\n— Не продам.\n\n"
        "— Жаль, — сказал сосед и ушёл."))
    assert told[1:4] == [
        "Сосед говорит: «Лодочник, продай лодку!»",
        "Кажется, лодочник говорит: «Не продам.»",
        "Сосед сказал: «Жаль». Сосед ушёл."]


def test_how_a_word_sounds_makes_no_other_word():
    told = told_text.again(told_text.read("Со\u0301звал дед соседей."))
    assert told == told_text.again(told_text.read("Созвал дед соседей."))


def test_a_doing_spoken_of_before_it_was_done_is_tied_to_the_words():
    told = told_text.read(
        "Король сказал: «Ступай и отвори окно!» Служанка пошла к стене. Служанка отворила окно.")
    assert [(told[line].line, told[of].line[:6]) for line, _, of, _ in told_text.foretold(told)
            ] == [("Служанка отворила окно.", "Король")]
