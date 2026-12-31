"""What a copied page puts between the lines of a sentence does not tear it."""

import pytest

from debilgi.language.pages import unbroken


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


@pytest.mark.parametrize("copied, meant", [
    ("Старый завод построил\nРис. 3. Общая схема.\nновый мост.\nОн стоит у реки.",
     "Старый завод построил\nновый мост.\nРис. 3. Общая схема.\nОн стоит у реки."),
    ("Старый завод построил\n47\nновый мост.", "Старый завод построил\nновый мост."),
    ("хлеб\n2\nмолоко\n3", "хлеб\n2\nмолоко\n3"),
    ("Приехали\nИванов и Петров.\nпотом все ушли.", "Приехали\nИванов и Петров.\nпотом все ушли.")])
def test_the_sentence_goes_on(copied, meant):
    assert unbroken(copied) == meant


def test_the_head_of_every_page_is_left_out():
    copied = "\n".join(
        f"Наш завод делает\nЗаписки завода\n{n}\nмашины номер {n}." for n in (5, 6, 7))
    assert "Записки" not in unbroken(copied) and unbroken(copied).count("машины номер") == 3


@pytest.mark.parametrize("line, many", [
    ("Напряжение растёт (рис. 3) вместе с длиной. Потом оно падает.", 2),
    ("Данные даны в табл. 2 ниже.", 1), ("Он пришёл. Она ушла (рано). Всё.", 3)])
def test_a_stop_within_brackets_ends_nothing(line, many):
    from debilgi.language.unread_parts import sentences_of

    assert len(sentences_of(line)) == many


@pytest.mark.parametrize("line, does", [
    ("Напряжение (рис. 3) растёт.", "расти"), ("Схема 1 показывает работу насоса.", "показывать")])
def test_a_reference_hides_no_doing(line, does):
    from debilgi.language.semantic_graph import read_thoughts

    assert does in {t.predicate.lemma for t in read_thoughts(line)}
