"""What was told in one language answers what is asked in another."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import distributional

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


@pytest.fixture
async def chat(tmp_path, monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    for flag in ("THINKING", "THINKING_GENERALIZE"):
        monkeypatch.setenv(f"DEBILGI_{flag}", "1")
    ready = distributional.ready_book
    monkeypatch.setattr(distributional, "ready_book", lambda name: (
        distributional._ROOT / "books" / name if name == "book.tongues.tsv" else ready(name)))
    spec = importlib.util.spec_from_file_location("offline_seed_harness_tongues", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        yield chat


@pytest.mark.parametrize("talk, answer", [
    (["Мысық балықты жеді.", "Балықты кім жеді?"], "Кошка съела рыбу."),
    (["Бала кілтті тапты.", "Кто нашёл ключ?"], "Мальчик нашёл ключ."),
    (["Мальчик нашёл ключ.", "Кілтті кім тапты?"], "Мальчик нашёл ключ."),
    (["Tom does not eat fish.", "Does Tom eat fish?"], "Tom не ест рыбу."),
    (["Ahmet İzmir'de yaşıyor.", "Ahmet nerede yaşıyor?"], "Ahmet живёт в İzmir."),
    # told in Kazakh, the rule in Russian
    (["Ержан аспаз.", "Все повара пьют чай.", "Ержан пьёт чай?"], "Ержан пьёт чай."),
])
async def test_across_languages(chat, talk, answer):
    for line in talk:
        said = await chat.say(line)
    assert said == answer
