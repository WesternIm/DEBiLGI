"""A word torn at the end of a printed line is one word again."""

import pytest

from debilgi.language import torn


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


@pytest.mark.parametrize("copied, meant", [
    ("Завод построил новую элек-\nтростанцию у реки", "Завод построил новую электростанцию у реки"),
    ("получили слабоне- однородное поле", "получили слабонеоднородное поле"),
    ("если кто-\nто придёт", "если кто-то придёт"),
    ("бело- и чёрно-синий", "бело- и чёрно-синий"),
    ("распада-\nКафедра", "распада-\nКафедра"),
    ("Вася - хороший человек", "Вася - хороший человек")])
def test_mended(copied, meant):
    assert torn.mended(copied) == meant


def test_off_the_text_is_as_it_was(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "false")
    assert torn.mended("элек-\nтростанция") == "элек-\nтростанция"
