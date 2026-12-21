"""Which words fall apart into senses (``DEBILGI_THOUGHT_SENSES``) in Telegram talks, the file
the Colab notebook ``scripts/colab/telegram_sample.ipynb`` writes (``{"turns": [...]}`` a
line). Prints each word that parts, its senses with how many uses and their own words, and a
few uses of each, to read by eye whether they are senses or noise.

    python scripts/offline/telegram_senses.py path/to/sample.jsonl [talks]
"""

from __future__ import annotations

import json
import os
import sys

for _flag in ("LANGUAGE", "IMAGE", "ROLES", "INFERENCE", "WIDE"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{_flag}", "1")

from debilgi.language.semantic_graph import read_thoughts, word_senses  # noqa: E402


def _shown(thought) -> str:
    return thought.predicate.lemma + "(" + ", ".join(
        f"{d.role}:{d.argument.head.lemma}" for d in thought.dependencies) + ")"


def main(path: str, talks: int | None = None) -> None:
    thoughts = []
    with open(path, encoding="utf-8") as file:
        for count, line in enumerate(file):
            if talks is not None and count >= talks:
                break
            for turn in json.loads(line)["turns"]:
                for said in turn.split("\n"):
                    said = said.strip()
                    if 3 <= len(said) <= 200:
                        thoughts.extend(read_thoughts(said, perspective="other"))
    senses = word_senses(thoughts)
    print(f"thoughts: {len(thoughts)}, words that part: {len(senses)}")
    for word, parts in sorted(senses.items(), key=lambda item: -sum(
            len(s.uses) for s in item[1])):
        print(word)
        for sense in parts:
            print(f"  {sense.name}: {len(sense.uses)} uses, like {', '.join(sense.marks[:5])}")
            for index in sense.uses[:3]:
                print(f"    {_shown(thoughts[index])}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
