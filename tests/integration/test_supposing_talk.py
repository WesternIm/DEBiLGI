"""What is only supposed, in a talk: said with a doubt, gone with its case, kept by nobody."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
CATS = ["Муся кошка.", "Мурка кошка.", "Алиса кошка.", "Муся любит рыбу.", "Мурка любит рыбу.",
        "Алиса любит рыбу.", "Ася кошка."]


@pytest.mark.parametrize("said, answer", [
    ([*CATS, "Ася любит рыбу?"], "Наверное, Ася любит рыбу."),
    # a case taken back takes the supposition back
    ([*CATS, "Ася любит рыбу?", "Мурка не любит рыбу.", "Ася любит рыбу?"],
     "Я не знаю, любит ли Ася рыбу."),
    ([*CATS, "Все кошки любят рыбу?"], "Наверное, все кошки любят рыбу."),
    ([*CATS, "Мурка не любит рыбу.", "Все кошки любят рыбу?"], "Мурка не любит рыбу."),
    # what was told is over what was supposed
    ([*CATS, "Ася любит рыбу?", "Нет.", "Ася любит рыбу?"], "Ася не любит рыбу."),
    # asked again it is still only supposed, and nothing follows from it
    ([*CATS, "Ася любит рыбу?", "Ася любит рыбу?"], "Наверное, Ася любит рыбу."),
    ([*CATS, "Ася любит рыбу?", "Кто любит рыбу?"], "Муся, Мурка и Алиса любят рыбу."),
])
async def test_it_supposes_and_says_so(tmp_path, monkeypatch, said, answer):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    book = HeardForms(holding=frozenset({"думать"}), asides=frozenset({"наверное"}))
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    spec = importlib.util.spec_from_file_location("offline_seed_harness_supposing", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    assert reply.casefold() == answer.casefold()
