"""What was read in a book, asked of in a talk: known by science, said in the asker's words."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms, shelf, taught
from debilgi.language.heard_forms import HeardForms

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
BOOK = """Хлорид натрия, или поваренная соль, растворяется в воде. Диоксид углерода, или
углекислый газ, не поддерживает горение. Кислород поддерживает горение. Растения поглощают
углекислый газ. Все металлы проводят ток. Медь — это металл. Сера не проводит ток.
"""


@pytest.mark.parametrize("said, answer", [
    (["Поваренная соль растворяется в воде?"], "Поваренная соль растворяется в воде."),
    (["Диоксид углерода поддерживает горение?"], "Диоксид углерода не поддерживает горение."),
    (["Что поддерживает горение?"], "Кислород поддерживает горение."),
    (["Красные кровяные тельца переносят кислород.", "Что переносят красные кровяные тельца?"],
     "Красные кровяные тельца переносят кислород."),
    (["Что поглощают растения?"], "Растения поглощают углекислый газ."),
    (["Медь проводит ток?", "Почему ты так думаешь?"],
     "Я читал, что все металлы проводят ток. Медь металл."),
    (["Сера проводит ток.", "Сера проводит ток?"],
     "Люди говорят, что сера проводит ток. Сера не проводит ток."),
    (["Волк боится огня.", "Чего боится волк?"], "Волк боится огня."),
    (["Молоток разбил стекло.", "Что разбило стекло?"], "Молоток разбил стекло."),
])
async def test_it_knows_from_a_book(tmp_path, monkeypatch, said, answer):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv(taught.ENV_DIR, str(tmp_path / "known"))
    book = HeardForms(holding=frozenset({"думать"}), asides=frozenset({"наверное"}), said={
        "соль": 90, "газ": 70, "углерод": 3})
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    shelf.folder().mkdir(parents=True)
    (shelf.folder() / "himiya.txt").write_text(BOOK, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["shelf"])
    shelf.main()
    spec = importlib.util.spec_from_file_location("offline_seed_harness_shelf", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply == answer
