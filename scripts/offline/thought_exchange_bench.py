"""Two agents talk in records of thought, with no text between them.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 python scripts/offline/thought_exchange_bench.py \
        TOLOKA_JSONL DIALOGUES_TSV --train-a 0:600 --train-b 600:1200 \
        --dialogues 3000:3040 [--turns 8] [--show 2] [--output OUT_JSON]

Stage Я4 of the language of thought. Each agent learns how people ask and answer from its own
slice of the training dialogues (``asked_roles``, ``learn_operations``, ``opening_questions``,
``answer_frames``):
two agents, two experiences. For a held-out dialogue of Toloka Persona Chat the two agents take
its two persona profiles as what they hold about themselves (read into thoughts in their own
view). Then they talk: each reply is made by ``respond_on_records`` and goes to the other agent
as the JSON of its records, never as words. The receiver turns the records to its own side
(``turned_thought``: the sender's «я» is its «ты»).

What a partner tells of itself is kept by the hearer as the partner's own word: one voice, an
opinion about the partner, never a fact about the world.

Measured:

- **wire_same**: records that arrive as the thought that was sent (JSON round trip).
- **text_same**: the same records said in Russian and read back by the receiver
  (``read_thoughts``): what a text channel would have carried. The gap is what words lose.
- **learned**: persona thoughts of one agent that the other holds afterwards, as the same
  proposition, out of the persona thoughts there are.
- per kind of move (answer, unknown, share, return, ask_gap, opening), and **repeats**: a
  thought said twice in one conversation (should be 0; an answer to a question asked again may
  be said again, **answered_again**), **stalls**: a turn with nothing to say.

Russian is printed only for the log (``--show``). Nothing is written to any database.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

from thought_generation_bench import _exchanges, _thoughts

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import (
    answer_frames,
    asked_roles,
    learn_operations,
    opening_questions,
    proposition_key,
    read_thoughts,
    respond_on_records,
    turned_thought,
)


def _key(thought) -> tuple:
    return proposition_key(thought), thought.clause_kind, thought.focus_role


def _span(spec: str) -> tuple[int, int]:
    low, high = spec.split(":")
    return int(low), int(high)


def _mind(corpus: Path, span: tuple[int, int]) -> dict:
    training = [(heard, answered) for _, _, heard, answered in _exchanges(corpus, *span)
                if heard]
    asked = asked_roles(t for heard, _ in training for t in heard)
    return {"asked": asked, "operations": learn_operations(training, asked),
            "openings": opening_questions(t for heard, _ in training for t in heard),
            "frames": answer_frames(training)}


def _personas(tsv: Path, low: int, high: int):
    csv.field_size_limit(sys.maxsize)
    with tsv.open(encoding="utf-8", newline="") as source:
        for index, row in enumerate(csv.DictReader(source, delimiter="\t")):
            if index >= high:
                break
            if index < low:
                continue
            yield index, tuple(
                tuple(html.unescape(line).strip() for line in re.split(
                    r"<br\s*/?>", re.sub(r"</?span[^>]*>", "", row[column])) if line.strip())
                for column in ("persona_1_profile", "persona_2_profile"))


def _say(thought) -> str:
    try:
        words = realize_thought(thought, limit=1)
    except Exception:  # noqa: BLE001 - a realizer crash only loses the log line
        return "?"
    return words[0].text if words else "?"


def _send(thoughts) -> str:
    return json.dumps([identity_graph(t) for t in thoughts], ensure_ascii=False)


def talk(minds, personas, turns: int, stats: Counter) -> list[str]:
    own = [tuple(t for line in persona for t in _thoughts(line, "agent")) for persona in personas]
    stats["persona_lines"] += sum(len(p) for p in personas)
    stats["persona_thoughts"] += sum(len(o) for o in own)
    said: list[list] = [[], []]
    partner: list[list] = [[], []]
    heard: tuple = ()
    log = []
    for turn in range(turns):
        speaker = turn % 2
        mind = minds[speaker]
        moves = respond_on_records(heard, own[speaker], asked=mind["asked"],
                                   operations=mind["operations"], openings=mind["openings"],
                                   frames=mind["frames"],
                                   said=tuple(said[speaker]))
        if not moves:
            stats["stalls"] += 1
            log.append(f"{'AB'[speaker]}: (молчит)")
            heard = ()
            continue
        sent = tuple(thought for _, thought in moves)
        for kind, thought in moves:
            stats[f"move:{kind}"] += 1
            again = _key(thought) in {_key(t) for t in said[speaker]}
            stats["answered_again" if kind == "answer" else "repeats"] += again
        said[speaker].extend(sent)
        record = _send(sent)
        stats["record_bytes"] += len(record.encode())
        arrived = tuple(thought_from_data(data) for data in json.loads(record))
        stats["records"] += len(sent)
        stats["wire_same"] += sum(_key(a) == _key(s) for a, s in zip(arrived, sent, strict=True))
        words = [_say(t) for t in sent]
        read = {_key(t) for line in words for t in read_thoughts(line, perspective="user")}
        stats["text_same"] += sum(_key(turned_thought(t)) in read for t in sent)
        heard = tuple(turned_thought(t) for t in arrived)
        hearer = 1 - speaker
        partner[hearer].extend(
            t for t in heard if t.clause_kind != "question"
            and any(d.argument.head.lemma in {"ты", "вы"} for d in t.dependencies))
        log.append(f"{'AB'[speaker]}: " + " ".join(
            f"[{kind}] {'не знаю: ' if kind == 'unknown' else ''}{text}"
            for (kind, _), text in zip(moves, words, strict=True)))
    for hearer in (0, 1):
        known = {proposition_key(turned_thought(t)) for t in partner[hearer]}
        theirs = {proposition_key(t) for t in own[1 - hearer] if t.clause_kind != "question"}
        stats["learned"] += len(theirs & known)
        stats["learnable"] += len(theirs)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("--train-a", default="0:600")
    parser.add_argument("--train-b", default="600:1200")
    parser.add_argument("--dialogues", default="3000:3040")
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--show", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    minds = (_mind(args.corpus, _span(args.train_a)), _mind(args.corpus, _span(args.train_b)))
    stats: Counter = Counter()
    logs = {}
    for index, personas in _personas(args.tsv, *_span(args.dialogues)):
        stats["conversations"] += 1
        logs[index] = {"personas": personas, "talk": talk(minds, personas, args.turns, stats)}
    result = dict(sorted(stats.items()))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    for index in list(logs)[: args.show]:
        print(f"\n# {index}: A = {' / '.join(logs[index]['personas'][0])}")
        print(f"#     B = {' / '.join(logs[index]['personas'][1])}")
        print("\n".join(logs[index]["talk"]))
    if args.output:
        args.output.write_text(json.dumps({"stats": result, "logs": logs}, ensure_ascii=False,
                                          indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
