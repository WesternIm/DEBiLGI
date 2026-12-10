"""Н6: the server's vectors come from people's messages there, never from the bot's own."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from debilgi.language import distributional
from debilgi.storage.database import Database

ROOT = Path(__file__).resolve().parents[2]


async def test_rebuild_reads_human_messages_of_one_guild(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "offline_seed_harness_n6", ROOT / "scripts" / "offline" / "seed_harness.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    corpus = tmp_path / "seed.jsonl"
    lines = ["я пью кофе утром", "люблю пить чай утром", "кофе горячий", "чай горячий"] * 3
    corpus.write_text(json.dumps({"dialogue": 0, "turns": [
        {"speaker": i % 2, "text": text} for i, text in enumerate(lines)]},
        ensure_ascii=False) + "\n", encoding="utf-8")
    path = tmp_path / "seed.sqlite3"
    await harness.seed(path, corpus, 1)
    monkeypatch.setenv(distributional.ENV_DIR, str(tmp_path / "vectors"))
    database = Database(path, ROOT / "migrations")
    await database.initialize()
    try:
        texts = await distributional.human_texts(database, harness.GUILD)
        assert sorted(texts) == sorted(lines)
        assert await distributional.human_texts(database, harness.GUILD + 1) == []
        embeddings = await distributional.rebuild(database, harness.GUILD)
    finally:
        await database.close()
    assert "кофе" in embeddings.vocabulary
    assert distributional.artifact_path(harness.GUILD).exists()
    assert not distributional.stale(harness.GUILD)
