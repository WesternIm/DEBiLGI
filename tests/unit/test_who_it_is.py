"""Who «он» is: picked by learnt hints, and the ties of the line may object."""
import pytest

from debilgi.language.who_it_is import book, meant, with_the_names

pytestmark = pytest.mark.skipif(book() is None, reason="no book of who it is")


def who(text):
    return [one.who for one in meant(text)]


def test_the_one_named_before_is_meant():
    assert who("Иванов приехал в Москву. Там он женился.") == ["иванов"]


def test_two_words_by_one_doing_are_two_people():
    assert who("Мария встретила Анну. Она подарила ей цветы.") == ["мария", "анна"]


def test_the_name_stands_where_he_was():
    (line, said, put), = with_the_names("Иванов приехал в Москву. Там он женился.")
    assert (line, said) == ("Там он женился.", "Там Иванов женился.")
    assert 0 < put[0].trust < 1


def test_no_one_before_and_no_one_is_meant():
    assert who("Он пришёл домой.") == []


def test_whose_it_is_is_left_as_it_was_said():
    assert not with_the_names("Олег продал гараж. Его сестра купила машину.")

