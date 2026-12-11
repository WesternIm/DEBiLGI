"""Two agents line up their graphs of meaning with no shared register of ids.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 python scripts/offline/thought_alignment_bench.py \
        TOLOKA_JSONL DIALOGUES_TSV --a 0:2500 --b 2500:5000 --anchors 300 \
        [--personas 3000:3040] [--rank 64] [--output OUT_JSON]

Stage Я5 of the language of thought. Each agent reads its own slice of the dialogues into
thoughts and keeps them as its own graph (``thought_graph``), its nodes under its own ids (a
salted hash: the two agents share no register). Each builds its own word vectors (Н6,
``distributional.build``) from the same slice.

Agent A names a few of its nodes by their initial form (the anchors: the most frequent words
whose initial form is the only reading of that word, which both agents have). It sends its
graph in its own ids, and for each node its cosines to the anchors in its own vector space,
never the words. Agent B lines A's nodes up with its own (``align_graphs``).

Measured, against the words the ids stand for (known to the bench, never to the agents):

- **aligned**, **correct**, **precision**; **recall** over the nodes both agents have that are
  not anchors; the same without vectors (``*_no_vectors``): what the edges alone give.
- **holes**: A's nodes that B has no word for; **holes_left** of them left unplaced (right) and
  **holes_forced** placed on some node of B (wrong).
- **decoded**: A's persona thoughts sent as ids and read by B through the alignment: **exact**
  (every node comes back as the same word), **unknown** (some node B cannot place: B knows what
  it does not understand and can ask), **wrong** (some node placed on another word).

Nothing is written to any database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from thought_exchange_bench import _personas, _span
from thought_generation_bench import _dialogues, _thoughts

from debilgi.language import distributional
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import align_graphs, thought_graph


def _agent(corpus: Path, span: tuple[int, int], salt: str, rank: int) -> dict:
    texts = [turn["text"] for turns in _dialogues(corpus, *span) for turn in turns]
    graph = thought_graph(t for text in texts for t in _thoughts(text, "user"))
    nodes = {node for edge in graph for node in (edge[0], edge[2])}
    ids = {node: salt + hashlib.sha1((salt + node).encode()).hexdigest()[:10] for node in nodes}
    frequency: Counter = Counter()
    for (head, _, dependent), count in graph.items():
        frequency[head] += count
        frequency[dependent] += count
    return {"graph": graph, "ids": ids, "words": {v: k for k, v in ids.items()},
            "frequency": frequency, "vectors": distributional.build(texts, rank=rank)}


def _in_ids(graph: Counter, ids: dict) -> Counter:
    return Counter({(ids[h], role, ids[d]): c for (h, role, d), c in graph.items()})


def _single_reading(word: str) -> bool:
    lemmas = {reading.lemma for reading in DEFAULT_MORPHOLOGY.parse_word(word)}
    return lemmas == {word}


def _profiles(agent: dict, anchors: list[str]) -> dict:
    vectors = agent["vectors"]
    rows = [vectors.index[word] for word in anchors]
    basis = vectors.vectors[rows]
    return {agent["ids"][word]: basis @ vectors.vectors[position]
            for word, position in vectors.index.items() if word in agent["ids"]}


def _score(matched: dict, a: dict, b: dict, anchors: set, shared: set) -> dict:
    stats: Counter = Counter()
    for their, (mine, _) in matched.items():
        word = a["words"][their]
        if word in anchors:
            continue
        stats["aligned"] += 1
        stats["correct"] += b["words"][mine] == word
        if word not in b["ids"]:
            stats["holes_forced"] += 1
    holes = set(a["ids"]) - set(b["ids"])
    stats["holes"] = len(holes)
    stats["holes_left"] = len(holes) - stats["holes_forced"]
    stats["shared_not_anchor"] = len(shared - anchors)
    stats["precision"] = round(stats["correct"] / stats["aligned"], 3) if stats["aligned"] else 0
    stats["recall"] = round(stats["correct"] / len(shared - anchors), 3) if shared else 0
    return dict(stats)


def _decode(thoughts, matched: dict, a: dict, b: dict) -> Counter:
    stats: Counter = Counter()
    for thought in thoughts:
        words = [thought.predicate.lemma] + [
            lexeme.lemma for d in thought.dependencies
            for lexeme in (d.argument.head, *d.argument.modifiers)]
        back = []
        for word in words:
            their = a["ids"].get(word)
            mine = matched.get(their, (None, 0))[0] if their else None
            back.append(b["words"].get(mine) if mine else None)
        stats["thoughts"] += 1
        if None in back:
            stats["unknown"] += 1
        elif back == words:
            stats["exact"] += 1
        else:
            stats["wrong"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("--a", default="0:2500")
    parser.add_argument("--b", default="2500:5000")
    parser.add_argument("--anchors", type=int, default=300)
    parser.add_argument("--personas", default="3000:3040")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    a = _agent(args.corpus, _span(args.a), "a", args.rank)
    b = _agent(args.corpus, _span(args.b), "b", args.rank)
    shared = set(a["ids"]) & set(b["ids"])
    usable = [w for w, _ in a["frequency"].most_common() if w in shared and _single_reading(w)
              and w in a["vectors"].index and w in b["vectors"].index]
    anchors = usable[: args.anchors]
    anchor_ids = {a["ids"][w]: b["ids"][w] for w in anchors}
    theirs, mine = _in_ids(a["graph"], a["ids"]), _in_ids(b["graph"], b["ids"])
    result: dict = {"nodes_a": len(a["ids"]), "nodes_b": len(b["ids"]), "shared": len(shared),
                    "anchors": len(anchors)}
    plain = align_graphs(theirs, mine, anchor_ids)
    result["no_vectors"] = _score(plain, a, b, set(anchors), shared)
    matched = align_graphs(theirs, mine, anchor_ids, their_profiles=_profiles(a, anchors),
                           my_profiles=_profiles(b, anchors))
    result["with_vectors"] = _score(matched, a, b, set(anchors), shared)
    persona = [t for _, (first, _) in _personas(args.tsv, *_span(args.personas))
               for line in first for t in _thoughts(line, "agent")]
    result["decoded"] = dict(_decode(persona, matched, a, b))
    result["decoded_no_vectors"] = dict(_decode(persona, plain, a, b))
    wrong = [(a["words"][t], b["words"][m], s) for t, (m, s) in matched.items()
             if a["words"][t] not in anchors and a["words"][t] != b["words"][m]]
    result["wrong_examples"] = wrong[:25]
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
