"""What is read in a book: only what was understood whole, under one name for each thing."""

from __future__ import annotations

import os

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms, shelf, taught
from debilgi.language.heard_forms import HeardForms
from debilgi.language.semantic_graph import read_thoughts

BOOK = """Хлорид натрия, или поваренная соль, растворяется в воде. Гидрокарбонат натрия
называют пищевой содой. Гидрокарбонат натрия реагирует с уксусом.

Все металлы проводят ток. Медь — это металл. Он часто встречается в природе.
"""


@pytest.fixture(autouse=True)
def books(tmp_path, monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv(taught.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(heard_forms, "heard", lambda: HeardForms(said={
        "соль": 90, "сода": 20, "поваренный": 3, "пищевой": 9, "натрий": 4}))
    (tmp_path / "books").mkdir()
    (tmp_path / "books" / "himiya.txt").write_text(BOOK, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["shelf"])
    assert shelf.stale()
    shelf.main()
    return tmp_path / "books"


def _roles(thought) -> dict:
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


def test_a_book_is_read_once(books):
    assert not shelf.stale()
    before = (books / shelf.SHELF).read_bytes()
    shelf.main()
    assert len((books / shelf.SHELF).read_bytes()) == len(before)
    (books / "himiya.txt").unlink()  # taken away, it is known no more
    assert shelf.stale()
    shelf.main()
    assert shelf.records() == () and shelf.names() == {}


def test_what_a_lesser_reader_made_of_a_book_is_not_kept(books, monkeypatch):
    whole = len(shelf.records())
    monkeypatch.setenv("DEBILGI_THOUGHT_PARTS", "0")
    assert shelf.stale()  # another reader
    for flag in THOUGHT_FLAGS:
        monkeypatch.delenv(f"DEBILGI_THOUGHT_{flag}")
    (books / shelf.SHELF).unlink()
    monkeypatch.setattr("os.environ", dict(os.environ))
    shelf.main()  # started with nothing turned on, it reads as it does for the talk
    monkeypatch.setenv("DEBILGI_THOUGHT_TAUGHT", "1")
    assert whole and len(shelf.records()) == whole and not shelf.stale()


def test_what_leans_on_other_sentences_is_left():
    told = {r.text for r in shelf.records()}
    assert "Все металлы проводят ток." in told and "Медь — это металл." in told
    assert not any(line.startswith("Он") for line in told)
    assert {r.origin for r in shelf.records()} == {"book"}


@pytest.mark.parametrize("line, kept", [
    ("Кит — это млекопитающее.", 1), ("Это млекопитающее.", 0), ("Кит дышит лёгкими.", 1),
    ("Золото не ржавеет.", 1), ("Все металлы блестят.", 1), ("Растения есть.", 0),
    ("Почему кит дышит?", 0), ("Полученные результаты были опубликованы в этой статье.", 0),
])
def test_what_is_understood(line, kept):
    assert len(shelf.understood(line)) == kept


@pytest.mark.parametrize("line, names", [
    ("Поваренная соль, или хлорид натрия, растворяется в воде.", ["соль", "хлорид"]),
    ("Диоксид углерода называют углекислым газом.", ["диоксид", "газ"]),
    ("Поваренную соль также называют хлоридом натрия.", ["соль", "хлорид"]),
    ("Эритроциты, или красные кровяные тельца, переносят кислород.", ["эритроцит", "тельце"]),
    ("Петя, или Вася, придёт завтра.", None), ("Книгу называют интересной.", None),
])
def test_two_names_of_one_thing(line, names):
    found = shelf.named_alike(line)
    assert (found and [a.head.lemma for a in found]) == names


def test_it_is_said_by_the_name_the_asker_used():
    asked = read_thoughts("Гидрокарбонат натрия реагирует с уксусом?", perspective="user")[0]
    plain = read_thoughts("Пищевая сода реагирует с уксусом?", perspective="user")[0]
    known = shelf.under_one_name(plain)
    assert _roles(known)["subject"] == "гидрокарбонат"
    told = next(r.conclusions[0] for r in shelf.bearing_on(known)
                if _roles(r.conclusions[0])["subject"] == "гидрокарбонат")
    assert _roles(shelf.as_asked(told, plain))["subject"] == "сода"
    assert _roles(shelf.as_asked(told, asked))["subject"] == "гидрокарбонат"
    # asked by neither name, it takes the one people say
    assert _roles(shelf.as_people_say(told))["subject"] == "сода"


def test_what_people_say_is_held_against_a_book():
    told = read_thoughts("Медь не проводит ток.", perspective="other")[0]
    instead = taught.against(told, shelf.bearing_on(told))
    assert instead is not None and not instead.negated


def test_what_a_book_writes_as_a_name_is_one():
    from debilgi.language.semantic_graph import called

    earth, air = (shelf.understood(line)[0] for line in (
        "Атмосфера защищает Землю.", "Дождь смывает землю."))
    assert [called(d.argument.head) for t in (earth, air) for d in t.dependencies
            if d.role == "direct_object"] == [True, False]


@pytest.mark.parametrize("text, short", [
    # made of the words before it, letter by letter
    ("Центральный процессор (ЦП) выполняет команды.", {"цп": "процессор"}),
    ("Больного лечат по совету всемирной организации здравоохранения (ВОЗ).",
     {"воз": "организация"}),
    # not made of them, but the text brings it in there, and always of one thing
    ("Оперативная память (ОЗУ) хранит данные. Данные лежат в оперативной памяти (ОЗУ).",
     {"озу": "память"}),
    ("Графический процессор (GPU) рисует. Кофеварка (GPU) варит кофе.", {}),
    # a place, a person, a note
    ("Завод (СССР) выпускал тракторы. Игорь (США) любит чай.", {}),
    ("Акула (см. рис. 2) плавает быстро. Рыба (ОНА) плавает.", {}),
])
def test_a_short_name_in_brackets_is_a_name(text, short):
    found = {name.head.lemma: thing.head.lemma for thing, name in shelf.shortened(
        shelf.sentences(text)) if not name.postmodifiers}
    assert found == short
