"""How well does the agent's language of thought carry what people say?

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 python scripts/offline/thought_language_bench.py \
        TOLOKA_JSONL --dialogues 3000:3040 [--show 30] [--output OUT_JSON]

A thought is the record the agent plans in before any wording (``ClauseThought``: the
predicate, its roles, whether it asks and what, its confidence and evidence). Two agents, or two
passes of thinking, would hand each other this record instead of text. For every line of the
held-out dialogues the bench measures three things:

- **read:** the line becomes thoughts (with the flag: ``read_thoughts``, one per clause or
  comma part, each keeping its question; without it: ``parse_proposition(allow_question=True)``,
  the reading the agent uses today: one thought per line, what is asked dropped);
- **record:** the thought, written as JSON and decoded (``identity_graph`` →
  ``thought_from_data``), is the same thought — what a second agent gets with no words between;
- **words:** the thought said in Russian (``realize_thought``) and read back by a second agent
  (perspective swapped: «ты» of the speaker is «ты» of the hearer's speaker) is the same thought,
  question and asked role included. A loss here is a loss of the human «decoration», not of the
  thought.

Nothing is written to any database; the flags come from the environment.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from debilgi.language.dialogue_learning import exchange_analysis
from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import parse_proposition, proposition_key, read_thoughts


def _read(text: str, perspective: str) -> tuple:
    structure = exchange_analysis(text)[0]
    if os.environ.get("DEBILGI_THOUGHT_LANGUAGE", "0").strip().lower() in {"1", "true", "yes",
                                                                           "on"}:
        return read_thoughts(structure, perspective=perspective)
    thought = parse_proposition(structure, allow_question=True, perspective=perspective,
                                tree=True)
    return () if thought is None else (thought,)


def _key(thought) -> tuple:
    return proposition_key(thought), thought.clause_kind, thought.focus_role


def _measure(thought, text: str, kind: str, stats: Counter, losses: list) -> None:
    stats[f"{kind}:thoughts"] += 1
    if thought.clause_kind == "question":
        stats[f"{kind}:thoughts_asking"] += 1
    record = json.dumps(identity_graph(thought), ensure_ascii=False)
    if _key(thought_from_data(json.loads(record))) == _key(thought):
        stats["record_same"] += 1
    else:
        stats["record_lost"] += 1
    try:
        surfaces = realize_thought(thought, limit=1)
    except Exception as error:  # noqa: BLE001 - a realizer crash is a measured loss
        stats["say_error"] += 1
        losses.append(("say_error", text, str(error)[:60]))
        return
    if not surfaces:
        stats[f"{kind}:unsayable"] += 1
        losses.append(("unsayable", text, ""))
        return
    said = surfaces[0].text
    try:
        heard = _read(said, "agent")
    except Exception:  # noqa: BLE001
        heard = ()
    if len(heard) == 1 and _key(heard[0]) == _key(thought):
        stats[f"{kind}:words_same"] += 1
    else:
        stats[f"{kind}:words_lost"] += 1
        losses.append(("words_lost", text, said))


def bench(corpus: Path, low: int, high: int) -> tuple[dict, list[tuple[str, str, str]]]:
    stats: Counter = Counter()
    losses: list[tuple[str, str, str]] = []
    for line in corpus.open(encoding="utf-8"):
        dialogue = json.loads(line)
        if not low <= dialogue["dialogue"] < high:
            continue
        for turn in dialogue["turns"]:
            text = turn["text"]
            stats["lines"] += 1
            kind = "question" if "?" in text else "statement"
            stats[f"{kind}:lines"] += 1
            try:
                thoughts = _read(text, "user")
            except Exception:  # noqa: BLE001 - a reader crash is a measured loss
                stats["read_error"] += 1
                continue
            if not thoughts:
                continue
            stats[f"{kind}:read"] += 1
            for thought in thoughts:
                _measure(thought, text, kind, stats, losses)
    return dict(sorted(stats.items())), losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--dialogues", default="3000:3040")
    parser.add_argument("--show", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    low, high = (int(part) for part in args.dialogues.split(":"))
    stats, losses = bench(args.corpus, low, high)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    for kind, text, said in losses[: args.show]:
        print(f"{kind} | {text} => {said}")
    if args.output:
        args.output.write_text(json.dumps({"stats": stats, "losses": losses},
                                          ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
