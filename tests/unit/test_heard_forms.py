"""What a book learned from lines of talk knows (``DEBILGI_THOUGHT_HEARD``). The lines here are
made up: the same few turns of phrase with the words changed, so that a word has company."""

import random
from dataclasses import replace

import pytest

from debilgi.language import heard_forms
from debilgi.language.semantic_graph import extract_meanings, read_thoughts

_WHO = ("я", "мы", "он", "она", "Петя", "Оля", "брат", "сосед", "друг")
_WHAT = ("рыбу", "кашу", "воду", "книгу", "газету", "музыку", "работу", "игру")
_DOES = {"я": 0, "мы": 1}
_LOVES = ("люблю", "любим", "любит")
_SEES = ("вижу", "видим", "видит")
_WANTS = ("хочу", "хотим", "хочет")
_HOW = ("тоже", "очень", "всегда", "часто", "редко", "сегодня", "вчера", "теперь", "давно")


def _talk(n=9000):
    pick = random.Random(1).choice
    for i in range(n):
        who, what, how = pick(_WHO), pick(_WHAT), pick(_HOW)
        form = _DOES.get(who, 2)
        if how == "тоже" and i % 3 == 0:
            how = "тож"
        yield pick((f"{who} {how} {_LOVES[form]} {what}",
                    f"{who} {how} {_SEES[form]} {what}, а {pick(_WHO)} {how}",
                    f"{who} {how} {_WANTS[form]} купить {what}",
                    f"ну {who} {how} {_LOVES[form]} {what}"))


@pytest.fixture(scope="module")
def book():
    return heard_forms.build(_talk(), chain_lines=3000)


@pytest.fixture
def heard(book, tmp_path, monkeypatch):
    book.save(tmp_path / "book.forms.json.gz")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "CONTENT", "ROLES", "FRAGMENTS",
                 "READING", "WHOLE_LINE", "PARTS", "HEARD"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_a_short_form_is_learned_from_the_company_it_keeps(book):
    assert book.written_for.get("тож") == "тоже"
    assert not {"очень", "люблю", "рыбу", "петя"} & set(book.written_for)


def test_a_line_is_put_right_word_by_word(book):
    assert book.put_right("Тож люблю рыбу, тож!") == "Тоже люблю рыбу, тоже!"
    assert book.put_right("ТОЖ") == "ТОЖ"  # letters people put in capitals may be a name


def test_which_doings_lead_to_another(book):
    assert {"любить", "видеть"} <= book.alone
    assert "хотеть" not in book.alone


def test_a_book_is_the_same_after_it_is_saved(book, tmp_path):
    book.save(tmp_path / "b.json.gz")
    again = heard_forms.HeardForms.load(tmp_path / "b.json.gz")
    assert (again.written_for, again.small, again.alone, again.common) == (
        book.written_for, book.small, book.alone, book.common)
    (_, one), (_, other) = book.weigh("она любит кашу"), again.weigh("она любит кашу")
    for a, b in zip(one, other, strict=True):
        assert a == pytest.approx(b, abs=0.02)


def test_the_neighbours_tell_which_form_a_word_is(book):
    tokens, kinds = book.weigh("брат часто видит воду")
    doing = sum(v for k, v in kinds[tokens.index("видит")].items() if k[0] == "V")
    assert doing > 0.9


def test_a_line_is_read_with_the_word_in_full(heard):
    (record,) = extract_meanings("Петя тож любит рыбу.", "e", perspective="user")
    (told,) = record.conclusions
    assert "тож" not in {d.argument.head.surface for d in told.dependencies}
    assert told.predicate.lemma == "любить"


def test_a_doing_no_one_goes_on_from_leads_to_no_other(heard):
    assert not any(d.role == "action_complement" for t in read_thoughts("Петя видит купить рыбу.")
                   for d in t.dependencies)


def test_without_the_flag_or_the_book_nothing_is_heard(heard, monkeypatch, tmp_path):
    assert heard_forms.heard() is not None
    monkeypatch.setenv("DEBILGI_THOUGHT_HEARD", "0")
    assert heard_forms.heard() is None
    monkeypatch.setenv("DEBILGI_THOUGHT_HEARD", "1")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path / "none"))
    assert heard_forms.heard() is None
    assert read_thoughts("Петя любит рыбу.")


def test_a_torn_book_is_no_book(heard, tmp_path):
    (tmp_path / "book.forms.json.gz").write_bytes(b"not a book")
    assert heard_forms.heard() is None


def test_the_line_tells_a_word_from_what_it_is_short_for(book):
    # as if people wrote «пену» for «очень»: a word of its own that mostly stands for another
    short = replace(book, written_for={"пену": "очень"})
    assert short.put_right("Петя пену любит рыбу") == "Петя очень любит рыбу"
    assert short.put_right("Петя хочет купить пену") == "Петя хочет купить пену"


def test_two_names_are_not_torn_by_what_is_said_aside(book):
    assert book.without_asides("Петя и Оля пришли") == "Петя и Оля пришли"
    assert book.without_asides("Петя типа умный") == "Петя умный"


def test_a_name_and_a_question_word_are_not_doubted(heard):
    assert read_thoughts("Маша теперь любит рыбу", perspective="other")
    assert read_thoughts("Как тебя зовут?", perspective="other")


def test_a_foreign_word_said_at_the_end_of_lines_names_nothing():
    from debilgi.language.heard_forms import foreign_aside, line_tokens

    lines = ["он упал xd", "ну и ладно xd", "вот это да xd", "она ушла xd", "мы дома xd",
             "я сижу в steam", "пойду в steam", "он в steam", "опять steam", "люблю steam"]
    assert foreign_aside([line_tokens(line) for line in lines]) == {"xd"}
