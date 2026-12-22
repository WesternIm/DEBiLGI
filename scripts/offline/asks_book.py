"""Learn what people ask about from their talks, and look at what was learned.

Run: PYTHONPATH=src DEBILGI_THOUGHT=all python scripts/offline/asks_book.py TALKS.jsonl OUT.json
TALKS.jsonl holds one talk a line: {"turns": [{"text": ...}, ...]} (``seed_harness.py toloka``
writes such a file). Put OUT as ``book.asks.json`` beside the other learned files
(``DEBILGI_DISTRIBUTIONAL_DIR``, by default ``data/distributional``).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from debilgi.config import apply_thought_profile
from debilgi.language.wondering import asked_of, build


def _talk(line: str):
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of

    result = []
    for turn in json.loads(line)["turns"]:
        for sentence in sentences_of(turn["text"]):
            try:
                result.append(asked_of(
                    sentence, read_thoughts(sentence, perspective="other")))
            except (ValueError, IndexError, KeyError):
                continue
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("talks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-every", type=int, default=0,
                        help="leave every Nth talk out, to check on it")
    given = parser.parse_args()
    apply_thought_profile()
    talks = [line for n, line in enumerate(given.talks.open(encoding="utf-8"))
             if not given.skip_every or n % given.skip_every]
    with Pool(given.workers) as pool:
        book = build(pool.imap(_talk, talks, chunksize=16))
    book.save(given.out)
    print(f"{len(talks)} talks, {book.lines} sentences, {len(book.doings)} doings people ask "
          f"about, {len(book.things)} things they ask which of")
    for doing, asked in sorted(book.doings.items(), key=lambda i: -i[1][0].talks)[:40]:
        print(" ", doing, ", ".join(
            f"{a.preposition or ''} {a.word[1] or a.word[0]} {a.talks}".strip() for a in asked))
