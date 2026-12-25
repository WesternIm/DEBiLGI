"""Offline DEBiLGI without Discord: build the bot on a SQLite file, seed it, chat with it.

Nothing here logs in to Discord or needs a bot token: the same core (event pipeline, reply
service, traces) runs on a local database and a local transport.
`scripts/probe_response_contract.py` loads this module through ``--harness`` (it needs
``build``, ``GUILD``, ``CHANNEL``, ``USER`` and ``BOT_ID``).

    # 1. the seed corpus (Toloka Persona Chat Rus, dialogues.tsv) -> JSONL, once
    python scripts/offline/seed_harness.py toloka dialogues.tsv seed.jsonl
    # 2. a seeded database from the first N dialogues (never the live bot's database)
    python scripts/offline/seed_harness.py seed /tmp/seed.sqlite3 seed.jsonl 600
    # 3. talk to it in the console, on a copy of the seeded database
    python scripts/offline/seed_harness.py chat /tmp/seed.sqlite3

    python scripts/offline/seed_harness.py tasks задачи.txt

Seed events are ordinary messages between other people
(``source='seed_corpus_toloka'``, ids ``seed:toloka:<dialogue>:<turn>``): language data, never
the agent's own experience or rewarded actions.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import hashlib
import html
import json
import os
import re
import sqlite3
import sys
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if __name__ in ("__main__", "__mp_main__"):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
GUILD = 1_700_000_000_000_000_001
CHANNEL = 1_700_000_000_000_000_002
USER = 1_700_000_000_000_000_100
BOT_ID = 1_700_000_000_000_000_007
SEED_SOURCE = "seed_corpus_toloka"
SEED_START = datetime(2026, 10, 1, 12, tzinfo=UTC)
def build(path: str):
    """(settings, database, repository, bot) on ``path``; the caller initializes the database
    and starts ``bot.pipeline``. The bot object never connects to Discord."""
    from debilgi.config import Settings
    from debilgi.discord.bot import create_bot
    from debilgi.events.repository import EventRepository
    from debilgi.storage.database import Database

    settings = dataclasses.replace(
        Settings.from_env(), discord_token=None, database_path=Path(path),
        migrations_path=ROOT / "migrations", test_replies_enabled=True,
        semantic_consultant_enabled=False, wikipedia_enabled=False,
        russian_reference_enabled=False, background_enabled=False)
    database = Database(settings.database_path, settings.migrations_path)
    repository = EventRepository(database)
    return settings, database, repository, create_bot(settings, database, repository)


# ------------------------------------------------------------------------------ corpus
_TURN = re.compile(r"<span class=participant_(\d)>(.*?)</span>", re.S)


def toloka_to_jsonl(tsv: Path, output: Path) -> int:
    """Toloka Persona Chat Rus ``dialogues.tsv`` -> one JSON line per dialogue:
    ``{"dialogue": i, "turns": [{"speaker": 0|1, "text": ...}]}`` in file order."""
    csv.field_size_limit(sys.maxsize)
    count = 0
    with (tsv.open(encoding="utf-8", newline="") as source,
          output.open("w", encoding="utf-8") as out):
        for row in csv.DictReader(source, delimiter="\t"):
            turns = []
            for speaker, raw in _TURN.findall(row["dialogue"]):
                text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
                text = re.sub(r"^\s*Пользователь\s*\d\s*:\s*", "", text)
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    turns.append({"speaker": int(speaker) - 1, "text": text})
            if turns:
                out.write(json.dumps({"dialogue": count, "turns": turns}, ensure_ascii=False))
                out.write("\n")
                count += 1
    return count


def read_dialogues(jsonl: Path, limit: int) -> list[dict]:
    dialogues = []
    with jsonl.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                dialogues.append(json.loads(line))
            if len(dialogues) >= limit:
                break
    return dialogues


def seed_events(dialogues):
    """Each dialogue: two people of the server talking in the channel, 40 s between turns, an
    hour between dialogues; a turn answers the previous one of the other speaker."""
    from debilgi.events.normalizer import normalize_message_created

    at = SEED_START
    message_id = 1_800_000_000_000_000_000
    for index, dialogue in enumerate(dialogues):
        number = dialogue.get("dialogue", index)
        people = (USER + 10 + 2 * index, USER + 11 + 2 * index)
        previous = None
        for turn_index, turn in enumerate(dialogue["turns"]):
            message_id += 1
            author = people[int(turn["speaker"]) % 2]
            event = normalize_message_created(
                message_id=message_id, guild_id=GUILD, channel_id=CHANNEL, author_id=author,
                created_at=at, content=turn["text"], author_is_bot=False,
                reply_to_message_id=previous[0] if previous and previous[1] != author else None,
                reply_to_author_id=previous[1] if previous and previous[1] != author else None,
                bot_user_id=BOT_ID)
            yield dataclasses.replace(event, event_id=f"seed:toloka:{number}:{turn_index + 1}",
                                      source=SEED_SOURCE)
            previous = (message_id, author)
            at += timedelta(seconds=40)
        at += timedelta(hours=1)


async def seed(path: Path, jsonl: Path, limit: int) -> dict:
    if path.exists():
        raise SystemExit(f"refusing to seed an existing database: {path}")
    dialogues = read_dialogues(jsonl, limit)
    _, database, _, bot = build(str(path))
    started = perf_counter()
    count = 0
    await database.initialize()
    await bot.pipeline.start()
    try:
        for index, event in enumerate(seed_events(dialogues)):
            await bot.pipeline.publish(event)
            count += 1
            if index % 200 == 0:
                await bot.pipeline.join()
        await bot.pipeline.join()
    finally:
        await bot.pipeline.stop()
        await database.close()
    failed = 0
    with closing(sqlite3.connect(path)) as raw:
        if raw.execute("SELECT 1 FROM sqlite_master WHERE name='event_processing'").fetchone():
            failed = raw.execute(
                "SELECT COUNT(*) FROM event_processing WHERE status='failed'").fetchone()[0]
    summary = {"dialogues": len(dialogues), "messages": count, "failed_events": failed,
               "seconds": round(perf_counter() - started, 1),
               "jsonl_sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest()}
    path.with_suffix(".seed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ------------------------------------------------------------------------------ console chat
class LocalTransport:
    """A local send: the receipt proves only simulated delivery, never Discord delivery."""

    def __init__(self):
        self.count = 0

    async def send(self, event, reply):
        self.count += 1
        return SimpleNamespace(id=2_900_000_000_000_000_000 + self.count,
                               created_at=event.utc_timestamp + timedelta(seconds=1))


class OfflineChat:
    """One person talking to the bot in the channel, through the same workflow as Discord."""

    def __init__(self, path: Path, *, person: int = 0, start: datetime | None = None):
        self.path = path
        self.person = person
        self.clock = start or datetime.now(UTC)
        self.previous = None
        self.message_id = 1_990_000_000_000_000_000
        self.transport = LocalTransport()
        self.last_reason = None

    async def __aenter__(self):
        from debilgi.discord.reply_workflow import ReplyWorkflow

        _, self.database, _, self.bot = build(str(self.path))
        await self.database.initialize()
        await self.bot.pipeline.start()
        self.workflow = ReplyWorkflow(SimpleNamespace(user=SimpleNamespace(id=BOT_ID)),
                                      self.bot.pipeline, self.bot.reply_service,
                                      self.bot.context_gate, self.bot.response_traces)
        return self

    async def __aexit__(self, *exc):
        await self.bot.pipeline.stop()
        await self.database.close()

    async def say(self, text: str, *, seconds: float = 40.0, reply: bool = True) -> str | None:
        """Send ``text`` as the person; return the bot's reply (None when it stays silent)."""
        from debilgi.events.normalizer import normalize_message_created

        self.clock += timedelta(seconds=seconds)
        self.message_id += 1
        linked = self.previous if reply else None
        event = normalize_message_created(
            message_id=self.message_id, guild_id=GUILD, channel_id=CHANNEL,
            author_id=USER + self.person, created_at=self.clock,
            content=f"<@{BOT_ID}>{text}", author_is_bot=False, bot_mentioned=True,
            bot_user_id=BOT_ID, reply_to_message_id=linked.id if linked else None,
            reply_to_author_id=BOT_ID if linked else None)
        await self.bot.pipeline.publish(event)
        prepared = await asyncio.wait_for(self.workflow.prepare(event), 600)
        sent = None
        self.last_source = None
        if prepared is not None:
            validated = await self.workflow.validate(event, prepared)
            if validated is not None:
                receipt = await self.transport.send(event, validated)
                await self.workflow.record_sent(event, validated, receipt)
                self.previous = receipt
                self.last_source = validated.response_source
                sent = validated.text
        await self.bot.pipeline.join()
        self.last_reason = None
        if sent is None:
            row = await self.database.fetchone(
                "SELECT failure_stage, failure_reason FROM language_response_traces "
                "WHERE source_event_id = ?", (event.event_id,))
            if row:
                self.last_reason = f"{row['failure_stage']}: {row['failure_reason']}"
        return sent


    async def react(self, emoji: str) -> bool:
        """The person puts ``emoji`` on the bot's last message (False when there is none)."""
        from debilgi.events.normalizer import normalize_reaction

        if self.previous is None:
            return False
        self.clock += timedelta(seconds=5)
        event = normalize_reaction(
            added=True, guild_id=GUILD, channel_id=CHANNEL, message_id=self.previous.id,
            actor_id=USER + self.person, target_id=BOT_ID, emoji=emoji, observed_at=self.clock)
        await self.bot.pipeline.publish(event)
        await self.bot.pipeline.join()
        return True


async def chat(path: Path, *, in_place: bool, person: int) -> None:
    from scripts.offline import console_files

    target = path
    if not in_place and path.exists():
        target = path.with_name(f"{path.stem}.chat-{datetime.now():%Y%m%d-%H%M%S}.sqlite3")
        with (closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as source,
              closing(sqlite3.connect(target)) as copy):
            source.backup(copy)
    print(f"DEBiLGI offline, database {target}. /wait N - N minutes pass, /who N - another "
          "person, /like и /dislike - реакция на последний ответ, /quit - exit.", flush=True)
    async with OfflineChat(target, person=person) as session:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, lambda: input("> "))
            line = line.strip()
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                break
            if line.startswith("/wait"):
                session.clock += timedelta(minutes=float(line.split()[1]))
                continue
            if line in {"/like", "/dislike"}:
                await session.react("👍" if line == "/like" else "👎")
                continue
            if line.startswith("/who"):
                session.person, session.previous = int(line.split()[1]), None
                continue
            name = console_files.request(line)
            if name is not None:
                reply = await console_files.inspect_file(session, name)
                if not reply:
                    print("DEBiLGI молчит", flush=True)
                    continue
            else:
                reply = await session.say(line)
            if reply:
                print(f"DEBiLGI: {reply}", flush=True)
            else:
                print(f"DEBiLGI молчит ({session.last_reason or 'без следа'})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    toloka = commands.add_parser("toloka", help="dialogues.tsv -> seed JSONL")
    toloka.add_argument("tsv", type=Path)
    toloka.add_argument("output", type=Path)
    seeding = commands.add_parser("seed", help="seed a new database from JSONL")
    seeding.add_argument("database", type=Path)
    seeding.add_argument("jsonl", type=Path)
    seeding.add_argument("limit", type=int, nargs="?", default=600)
    talking = commands.add_parser("chat", help="talk to the bot in the console")
    talking.add_argument("database", type=Path)
    talking.add_argument("--in-place", action="store_true",
                         help="write into this database instead of a fresh copy")
    talking.add_argument("--person", type=int, default=0)
    tasks = commands.add_parser("tasks", help="independent questions with optional TSV answers")
    tasks.add_argument("path", type=Path)
    tasks.add_argument("--jobs", type=int, help="limit the number of worker processes")
    sound = commands.add_parser("sound-shadow", help="local opt-in form disagreements")
    sound.add_argument("training", type=Path)
    sound.add_argument("queries", type=Path)
    sound.add_argument("--language", default="ru")
    sound.add_argument("--mode", choices=("real", "shuffle", "letters"), default="real")
    args = parser.parse_args()
    if args.command == "sound-shadow":
        from scripts.offline.sound_shadow import run as sound_shadow

        try:
            sound_shadow(args.training, args.queries, args.language, args.mode)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.command in {"chat", "tasks"}:
        os.environ.setdefault("DEBILGI_THOUGHT", "all")
    if args.command == "tasks":
        from scripts.offline.batch_tasks import run

        if args.jobs is not None and args.jobs < 1:
            parser.error("--jobs must be positive")
        try:
            raise SystemExit(run(args.path, args.jobs))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "toloka":
        print(f"{toloka_to_jsonl(args.tsv, args.output)} dialogues -> {args.output}")
    elif args.command == "seed":
        print(json.dumps(asyncio.run(seed(args.database, args.jsonl, args.limit)), indent=2))
    else:
        with suppress(EOFError, KeyboardInterrupt):
            asyncio.run(chat(args.database, in_place=args.in_place, person=args.person))


if __name__ == "__main__":
    main()
