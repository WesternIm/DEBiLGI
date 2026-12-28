"""A game is played in the same talk as everything else is said in."""

import importlib.util
import sys
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

ROOT = Path(__file__).resolve().parents[2]


def _harness():
    if "seed_harness_table" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "seed_harness_table", ROOT / "scripts" / "offline" / "seed_harness.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["seed_harness_table"] = module
        spec.loader.exec_module(module)
    return sys.modules["seed_harness_table"]


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


async def _talk(tmp_path, *lines):
    async with _harness().OfflineChat(tmp_path / "a.sqlite3") as chat:
        return [await chat.say(line, reply=False) for line in lines]


@pytest.mark.asyncio
async def test_a_game_goes_on_in_talk(tmp_path):
    said = await _talk(tmp_path, "Кот спит.", "Сыграем в крестики-нолики?", "5",
                       "Кто спит?", "Хватит")
    assert "Ты первый" in said[1]
    assert said[2].startswith("Мой ход")
    assert "Мой ход" not in (said[3] or "")
    assert said[4] == "Хорошо, закончили."


@pytest.mark.asyncio
async def test_off_no_game_is_begun(tmp_path, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TABLE", "0")  # (told so: a profile adds what is not told)
    said = await _talk(tmp_path, "Сыграем в крестики-нолики?", "5")
    assert "Ты первый" not in (said[0] or "")
    assert not (said[1] or "").startswith("Мой ход")
