"""A long offline dialogue with reactions: does the arbitration learn anything useful?

Usage::

    python scripts/offline/learning_run.py SEED_DB TOLOKA_JSONL OUT_JSON \
        --train 1000:1150 --eval 3000:3040 [--turns 8] [--night 150]

The seed database is copied first (the copy is ``OUT_JSON`` with ``.sqlite3``). Held-out Toloka
dialogues are replayed: the person says the lines of one side, the bot answers each. In the
training phase the simulated person reacts to the bot's reply, in the evaluation phase it does
not. The flags of the run come from the environment, as for the bot.

The reaction rule is the experiment's own proxy for a person, not part of the bot:

- 👎 when the reply asks what was meant («спрашиваешь») or repeats one of the bot's last
  five replies in this dialogue;
- 👍 when the reply shares a content word with what the person just said or with what the real
  person of the corpus answered there;
- nothing otherwise (silence gets nothing either).

Every ``--night`` turns a night passes: with ``DEBILGI_SLEEP_REPLAY`` the learned weights are
consolidated, as the sleep cycle would.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_harness import GUILD, OfflineChat, read_dialogues  # noqa: E402

from debilgi.language.content import content_lemmas  # noqa: E402

PEOPLE = 20


def span(value: str) -> range:
    start, end = value.split(":")
    return range(int(start), int(end))


def lines(dialogue: list[dict], limit: int) -> list[tuple[str, str]]:
    """(person's line, the other side's next line) for the side that speaks first."""
    turns = [t for t in dialogue if t["text"].strip()]
    if not turns:
        return []
    person = turns[0]["speaker"]
    pairs = []
    for index, turn in enumerate(turns):
        if turn["speaker"] != person:
            continue
        gold = next((t["text"] for t in turns[index + 1:] if t["speaker"] != person), "")
        pairs.append((turn["text"], gold))
    return pairs[:limit]


def judge(reply: str | None, prompt: str, gold: str, recent: list[str]) -> str:
    if not reply:
        return "silent"
    norm = reply.casefold().strip(" .!?)")
    if "спрашиваешь" in norm or norm in recent[-5:]:
        return "bad"
    words = set(content_lemmas(reply))
    if words & (set(content_lemmas(prompt)) | set(content_lemmas(gold))):
        return "good"
    return "neutral"


async def run(args) -> dict:
    database = args.out.with_suffix(".sqlite3")
    shutil.copy(args.seed, database)
    dialogues = read_dialogues(args.jsonl, max(span(args.eval).stop, span(args.train).stop))
    phases = (("train", span(args.train)), ("eval", span(args.eval)))
    clock = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    report: dict = {"flags": {k: v for k, v in sorted(os.environ.items())
                              if k.startswith("DEBILGI_")}, "phases": {}}
    turn_count = 0
    started = perf_counter()
    async with OfflineChat(database, start=clock) as chat:
        repository = chat.bot.arbitration_repository
        for phase, indices in phases:
            blocks: list[Counter] = []
            replies: list[str] = []
            block = Counter()
            for number, dialogue_index in enumerate(indices):
                chat.person, chat.previous = number % PEOPLE, None
                chat.clock += timedelta(hours=1)
                recent: list[str] = []
                for prompt, gold in lines(dialogues[dialogue_index]["turns"], args.turns):
                    reply = await chat.say(prompt)
                    verdict = judge(reply, prompt, gold, recent)
                    block[verdict] += 1
                    if reply:
                        recent.append(reply.casefold().strip(" .!?)"))
                        replies.append(reply)
                    if phase == "train" and verdict in {"good", "bad"}:
                        await chat.react("👍" if verdict == "good" else "👎")
                    turn_count += 1
                    if sum(block.values()) >= args.block:
                        blocks.append(block)
                        block = Counter()
                    if phase == "train" and turn_count % args.night == 0:
                        await repository.sleep_consolidate(GUILD, chat.clock)
                        chat.clock += timedelta(hours=8)
            if block:
                blocks.append(block)
            total = sum(blocks, Counter())
            turns = sum(total.values())
            report["phases"][phase] = {
                "turns": turns,
                **{k: total[k] for k in ("good", "neutral", "bad", "silent")},
                "good_share": round(total["good"] / turns, 3) if turns else 0.0,
                "bad_share": round(total["bad"] / turns, 3) if turns else 0.0,
                "distinct_replies": len(set(replies)),
                "top_replies": Counter(replies).most_common(8),
                "blocks": [dict(b) for b in blocks],
            }
        profile = await repository.profile(GUILD)
        report["profile_observations"] = profile.observations
        row = await chat.database.fetchone(
            "SELECT COUNT(*) n FROM language_arbitration_feedback")
        report["feedback_rows"] = row["n"] if row else 0
    report["seconds"] = round(perf_counter() - started, 1)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.keep:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{database}{suffix}").unlink(missing_ok=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seed", type=Path)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", default="1000:1150")
    parser.add_argument("--eval", default="3000:3040")
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--night", type=int, default=150)
    parser.add_argument("--block", type=int, default=100)
    parser.add_argument("--keep", action="store_true", help="keep the database copy")
    report = asyncio.run(run(parser.parse_args()))
    for phase, data in report["phases"].items():
        print(phase, {k: v for k, v in data.items() if k not in {"blocks", "top_replies"}})
    print("feedback rows", report["feedback_rows"], "seconds", report["seconds"])


if __name__ == "__main__":
    main()
