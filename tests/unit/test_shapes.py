"""What the lines of a text are, told by how they look (lines of open articles and answers)."""

import pytest

from debilgi.language import shapes, shelf

# (Википедия, «Акасио», CC BY-SA)
ARTICLE = ("Акасио Кордейру Баррету — бразильский футболист, выступавший на позиции вратаря.\n\n"
           "Биография\nАкасио провёл большую часть своей футбольной карьеры, защищая ворота "
           "бразильского клуба «Васко да Гама». В 1988 году он в течение 879 минут сохранял свои "
           "ворота в неприкосновенности.\n\nАкасио попал в состав сборной Бразилии на чемпионате "
           "мира 1990 года.\n\nДостижения\nВаско да Гама\nЧемпион Бразилии (1): 1989\n"
           "Чемпион штата Рио-де-Жанейро (3): 1982, 1987, 1988\n"
           "Кубок Гуанабара (3): 1986, 1987, 1990")
ANSWER = ("Вам надо экранировать одиночные кавычки в скрипте.\n\n"
          "for (var i = 0; i < rows.length; i++) {\n    show(rows[i].name);\n}\n\n"
          "На первой такой кавычке строка прерывается.")


def told(text):
    return {line: shape for shape, line in shapes.shapes(text)}


def test_a_heading_is_not_the_text_under_it():
    found = told(ARTICLE)
    assert found["Биография"] == found["Достижения"] == "head"
    assert found[ARTICLE.split("\n")[0]] == "text"
    assert found["Кубок Гуанабара (3): 1986, 1987, 1990"] == "item"


@pytest.mark.parametrize("bare", [False, True])
def test_code_is_told_with_and_without_its_indents(bare):
    text = "\n".join(map(str.strip, ANSWER.split("\n"))) if bare else ANSWER
    assert [shape for shape, _ in shapes.shapes(text)] == ["text", "code", "code", "code", "text"]


def test_every_line_that_holds_anything_is_told_once_and_in_its_order():
    assert [line for _, line in shapes.shapes(ANSWER)] == [
        line for line in ANSWER.split("\n") if line.strip()]
    assert shapes.shapes("") == shapes.shapes("\n \n") == ()


def test_a_sentence_of_a_book_does_not_run_through_a_heading_or_code(monkeypatch):
    for flag in ("LANGUAGE", "PARTS", "RULES", "INFERENCE", "LOOSE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    assert not [s for s in shelf.sentences(ARTICLE) if "Биография" in s]
    assert not [s for s in shelf.sentences(ANSWER) if "rows" in s]
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert [s for s in shelf.sentences(ARTICLE) if s.startswith("Биография Акасио")]
