"""The Discord-free harness seeds a database and runs a turn through the reply workflow."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from contextlib import closing
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"


def _harness():
    spec = importlib.util.spec_from_file_location("offline_seed_harness", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_toloka_rows_become_dialogues(tmp_path):
    harness = _harness()
    tsv = tmp_path / "dialogues.tsv"
    tsv.write_text(
        "persona_1_profile\tpersona_2_profile\tdialogue\n"
        '"p1"\t"p2"\t"<span class=participant_2>Пользователь 2: Привет)</span><br />'
        '<span class=participant_1>Пользователь 1: Здравствуй<br />)</span><br />"\n',
        encoding="utf-8")
    output = tmp_path / "seed.jsonl"
    assert harness.toloka_to_jsonl(tsv, output) == 1
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row == {"dialogue": 0, "turns": [{"speaker": 1, "text": "Привет)"},
                                            {"speaker": 0, "text": "Здравствуй )"}]}


async def test_seed_and_one_offline_turn(tmp_path, monkeypatch):
    harness = _harness()
    corpus = tmp_path / "seed.jsonl"
    corpus.write_text(json.dumps({"dialogue": 7, "turns": [
        {"speaker": 0, "text": "привет, как дела?"},
        {"speaker": 1, "text": "нормально, вот чай пью"},
    ]}, ensure_ascii=False) + "\n", encoding="utf-8")
    database = tmp_path / "seed.sqlite3"
    summary = await harness.seed(database, corpus, 10)
    assert summary["messages"] == 2 and summary["failed_events"] == 0
    with closing(sqlite3.connect(database)) as raw:
        ids = [r[0] for r in raw.execute(
            "SELECT event_id FROM events WHERE source = ? ORDER BY event_id",
            (harness.SEED_SOURCE,))]
    assert ids == ["seed:toloka:7:1", "seed:toloka:7:2"]

    async with harness.OfflineChat(database) as session:
        reply = await session.say("привет")
        assert reply is not None or session.last_reason
    with closing(sqlite3.connect(database)) as raw:
        traces = raw.execute("SELECT COUNT(*) FROM language_response_traces").fetchone()[0]
    assert traces == 1


async def test_a_reaction_reaches_the_bots_last_message(tmp_path):
    harness = _harness()
    database = tmp_path / "react.sqlite3"
    async with harness.OfflineChat(database) as session:
        assert not await session.react("👍")  # nothing sent yet
        session.previous = type("Receipt", (), {"id": 2_900_000_000_000_000_001})()
        assert await session.react("👍")
    with closing(sqlite3.connect(database)) as raw:
        kinds = [r[0] for r in raw.execute(
            "SELECT event_type FROM events WHERE event_type LIKE 'REACTION%'")]
    assert kinds == ["REACTION_ADDED"]


def test_the_learning_runs_proxy_person_judges_replies():
    spec = importlib.util.spec_from_file_location(
        "offline_learning_run", HARNESS.with_name("learning_run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.judge(None, "привет", "", []) == "silent"
    assert module.judge("О чём ты спрашиваешь?", "так какую?", "", []) == "bad"
    assert module.judge("ого)", "я пью чай", "", ["ого"]) == "bad"
    assert module.judge("люблю чай", "я пью чай", "", []) == "good"
    assert module.judge("ого)", "я пью чай", "", []) == "neutral"
    assert module.lines([{"speaker": 1, "text": "привет"}, {"speaker": 0, "text": "здравствуй"},
                         {"speaker": 1, "text": "как дела"}], 8) == [
        ("привет", "здравствуй"), ("как дела", "")]
