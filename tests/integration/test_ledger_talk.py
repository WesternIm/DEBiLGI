"""A word that closes lists is found from the lists one wrote, and then used."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
BILLS = ["Хлеб 30, сыр 40, куро 70", "Чай 15, мёд 20, соль 5, куро 40", "Мыло 12, нитки 7, куро 19"]


@pytest.fixture(autouse=True)
def all_on(monkeypatch, tmp_path):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)


async def _talk(tmp_path, said) -> str:
    spec = importlib.util.spec_from_file_location("offline_seed_harness_ledger", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    return reply


@pytest.mark.parametrize("said, answer", [
    (["Рис 25, перец 6, куро?"], "Наверное, 25 + 6 = 31."),
    (["Рис 25, перец 6, куро?", "Почему?"],
     "У слова «куро» стоит сумма чисел перед ним: 12 + 7 = 19. Сошлось 3 из 3."),
    (["Что такое куро?"],
     "Наверное, у слова «куро» стоит сумма чисел перед ним: 12 + 7 = 19. Сошлось 3 из 3."),
])
async def test_the_word_is_found_and_used(tmp_path, said, answer):
    assert await _talk(tmp_path, [*BILLS, *said]) == answer


async def test_one_list_is_not_enough(tmp_path):
    assert "сумма" not in (await _talk(tmp_path, [BILLS[0], "Что такое куро?"]) or "")
