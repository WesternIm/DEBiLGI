"""Do the thoughts the agent makes from parts meet what people answer?

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 python scripts/offline/thought_generation_bench.py \
        TOLOKA_JSONL --train 0:600 --dialogues 3000:3040 [--show 20] [--output OUT_JSON]

Stage Я3 of the language of thought. ``derive_thoughts`` makes new thoughts from the parts of
a heard one (asks about a role it leaves open, returns a question, wonders the same of the agent)
instead of picking a stored reply. Which roles of a verb are asked, and with which word, is
learned from the questions people ask in the training dialogues (``asked_roles``).

For each turn of the held-out dialogues and the next turn of the other speaker, the heard turn
is read into thoughts in the hearer's view, and so is the reply (the replier is the agent; its
elliptic parts, «Учителем, а ты?», are read on the heard thoughts). An
operation **meets** a reply when one of its made thoughts is one of the reply's thoughts (same
proposition, same kind, same asked role). ``self`` also counts a reply that states it
(«я тоже …»), since the made thought is the agent's question to itself. ``same_predicate`` counts
replies that reuse a heard predicate at all: an upper bound for making a reply from the heard
thought's parts. **frame** counts a reply that shares a made thought's verb, subject, polarity
and roles but not what fills them: the reply of a person whose own experience filled the frame.

Which operation people take, and where (asking or telling, about whom), is learned from the
training pairs too (``learn_operations``): **ranked_frame** counts pairs where the made thought
with the best learned weight meets the reply at frame level; **first_frame** is the same for the
first made thought, with no weights.

Nothing is written to any database; the flags come from the environment.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from debilgi.language.dialogue_learning import exchange_analysis
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import (
    asked_roles,
    derive_thoughts,
    learn_operations,
    proposition_key,
    ranked_thoughts,
    read_thoughts,
    thought_frame,
)


def _thoughts(text: str, perspective: str, heard: tuple = ()) -> tuple:
    try:
        return read_thoughts(exchange_analysis(text)[0], perspective=perspective, heard=heard)
    except Exception:  # noqa: BLE001 - a reader crash is a turn with no thought
        return ()


def _dialogues(corpus: Path, low: int, high: int):
    for line in corpus.open(encoding="utf-8"):
        dialogue = json.loads(line)
        if low <= dialogue["dialogue"] < high:
            yield dialogue["turns"]


def _key(thought) -> tuple:
    return proposition_key(thought), thought.clause_kind, thought.focus_role


def _exchanges(corpus: Path, low: int, high: int):
    """(heard turn, reply turn, heard thoughts, reply thoughts) in the replier's view."""
    for turns in _dialogues(corpus, low, high):
        for index, turn in enumerate(turns):
            reply = next((later for later in turns[index + 1:]
                          if later["speaker"] != turn["speaker"]), None)
            if reply is None:
                continue
            heard = _thoughts(turn["text"], "user")
            yield turn["text"], reply["text"], heard, (
                _thoughts(reply["text"], "agent", heard) if heard else ())


def bench(corpus: Path, train: tuple[int, int], held: tuple[int, int]) -> tuple[dict, list]:
    training = [(heard, answered) for _, _, heard, answered in _exchanges(corpus, *train)
                if heard]
    asked = asked_roles(thought for heard, _ in training for thought in heard)
    operations = learn_operations(training, asked)
    stats: Counter = Counter({"asked_places": len(asked), "train_pairs": len(training)})
    shown: list = []
    for said, replied, heard, answered in _exchanges(corpus, *held):
        if not heard:
            continue
        stats["pairs_heard"] += 1
        if not answered:
            continue
        stats["pairs"] += 1
        keys = {_key(t) for t in answered}
        propositions = {proposition_key(t) for t in answered}
        frames = {thought_frame(t) for t in answered}
        if {t.predicate.lemma for t in heard} & {t.predicate.lemma for t in answered}:
            stats["same_predicate"] += 1
        met: set[str] = set()
        framed: set[str] = set()
        candidates = []
        for thought in heard:
            candidates.extend(ranked_thoughts(thought, asked, operations))
            for operation, made in derive_thoughts(thought, asked):
                stats[f"made:{operation}"] += 1
                if thought_frame(made) in frames:
                    framed.add(operation)
                if _key(made) in keys or operation == "self" and (
                        proposition_key(made) in propositions):
                    met.add(operation)
        for operation in met:
            stats[f"met:{operation}"] += 1
        for operation in framed:
            stats[f"frame:{operation}"] += 1
        stats["met_any"] += bool(met)
        stats["frame_any"] += bool(framed)
        if candidates:
            stats["made_any"] += 1
            stats["first_frame"] += thought_frame(candidates[0][1]) in frames
            best = max(candidates, key=lambda item: item[2])
            if thought_frame(best[1]) in frames:
                stats["ranked_frame"] += 1
                if len(shown) < 200:
                    words = realize_thought(best[1], limit=1)
                    shown.append((best[0], said, replied, words[0].text if words else ""))
    result: dict = dict(sorted(stats.items()))
    result["rates"] = {f"{operation}:{kind}:{about}": f"{met}/{made}"
                       for (operation, (kind, about)), (made, met) in sorted(operations.items())}
    return result, shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--train", default="0:600")
    parser.add_argument("--dialogues", default="3000:3040")
    parser.add_argument("--show", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train = tuple(int(part) for part in args.train.split(":"))
    held = tuple(int(part) for part in args.dialogues.split(":"))
    stats, shown = bench(args.corpus, train, held)  # type: ignore[arg-type]
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    for operation, heard, reply, made in shown[: args.show]:
        print(f"{operation} | {heard} => {made} | человек: {reply}")
    if args.output:
        args.output.write_text(json.dumps({"stats": stats, "met": shown}, ensure_ascii=False,
                                          indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
