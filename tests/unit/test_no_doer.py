"""Doings nobody does («мне пришлось уйти»): which verbs are said so is counted from talk."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.semantic_graph import read_thoughts

LINES = ["мне пришлось уйти", "ему пришлось ждать", "нам пришлось идти домой", "придётся ждать",
         "ей удалось найти ключ", "мне удалось уйти", "не удалось найти", "удалось купить",
         "мне хочется спать", "ей хочется есть", "хочется домой", "мне не хочется спать",
         "он решил уйти", "она решила уйти", "я решил ждать", "они решили ждать", "он взял ключ",
         "она взяла его за руку", "петя любит рыбу", "маша взяла торт", "он ушёл из дома"] * 12


@pytest.fixture
def heard(monkeypatch, tmp_path):
    from debilgi.language import heard_forms

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    path = tmp_path / "book.forms.json.gz"
    heard_forms.build(LINES).save(path)
    monkeypatch.setattr(heard_forms, "book_path", lambda: path)


def places(line):
    return [(t.predicate.lemma, {d.role: d.argument.head.surface.casefold()
                                 for d in t.dependencies})
            for t in read_thoughts(line, perspective="other")]


def test_what_nobody_does_is_told_of_whom_it_befell(heard):
    assert places("Маше удалось поймать рыбу.") == [("удаться", {
        "action_complement": "поймать", "direct_object": "рыбу", "indirect_object": "маше"})]
    assert places("Пете пришлось уйти.") == [("прийтись", {
        "action_complement": "уйти", "indirect_object": "пете"})]


def test_what_is_to_be_done_may_have_its_thing_before_it(heard):
    assert places("Окно можно открыть.") == [("можно", {
        "action_complement": "открыть", "direct_object": "окно"})]
    assert places("Кота нельзя трогать.") == [("нельзя", {
        "action_complement": "трогать", "direct_object": "кота"})]
    assert places("Пете хлеб нужно купить.") == [("нужно", {
        "action_complement": "купить", "direct_object": "хлеб", "indirect_object": "пете"})]
    assert places("3 билета можно купить на 900 рублей.") == [("можно", {
        "action_complement": "купить", "direct_object": "билета",
        "unread": "на 900 рублей"})]
    for line in ("Дома нужно убрать.", "Стол надо стоять.", "Заимствование не есть плохо."):
        assert not places(line)


def test_a_broken_form_gets_no_doer_of_its_own(heard):
    for line in ("Удамся поймать рыбу.", "Пете пришёлся уйти.", "Маше удался поймать рыбу."):
        assert places(line) == []


def test_what_someone_does_is_still_theirs(heard):
    assert places("Петя решил уйти.")[0][1]["subject"] == "петя"


def test_an_unknown_name_in_front_does_the_doing(heard):
    assert places("Зуга взял ключ.")[0][1]["subject"] == "зуга"


def test_a_thing_told_of_apart_is_kept(heard, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert places("Книгу, которую нашёл в шкафу, читал.")[0][1]["direct_object"] == "книгу"
    assert places("Книгу, которые нашёл в шкафу, читал.") == []


@pytest.mark.parametrize("line", [
    "Мне кажусь странным.",  # to oneself is «себе»
    "Пора были связываться с ним.",
    "Собака ползла с перебитым хребтами.",
])
def test_broken_lines_do_not_go_through(heard, line):
    assert read_thoughts(line, perspective="other") == ()


MISSING = ["врача там не оказалось", "хлеба не оказалось", "его там не оказалось", "я не вышел",
           "ничего не вышло", "ничего не выйдет", "ничего у них не вышло", "мы не вышли на улицу",
           "я не выхожу", "они не вышли к нам", "она не вышла", "ничего не боюсь", "вы не вышли",
           "никого не боюсь", "собаки не боимся", "он ничего не боится", "я не оказался там",
           "она не оказалась дома", "они не оказались друзьями", "ничего не боялись"] * 6


def test_what_is_not_there_is_done_by_no_one(monkeypatch, tmp_path):
    """«Врача не оказалось», and never «врача не оказался»; «ничего не боюсь» all the same."""
    from debilgi.language import heard_forms

    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    path = tmp_path / "book.forms.json.gz"
    book = heard_forms.build(MISSING)
    assert book.of_missing == {"выйти", "оказаться"}
    book.save(path)
    monkeypatch.setattr(heard_forms, "book_path", lambda: path)
    assert places("Ничего не выйду.") == []
    assert places("Врача там не окажусь.") == []
    for line, doing in (("Из дома не выйду.", "выйти"), ("Ничего не боюсь.", "бояться"),
                        ("Я там не окажусь.", "оказаться")):
        assert [d for d, _ in places(line)] == [doing]
