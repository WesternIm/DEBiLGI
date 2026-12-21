"""Languages found by DEBiLGI itself in real conversations (the Colab notebook
``scripts/colab/real_dialogues.ipynb`` writes them, one talk a line: ``{lang, source, lines}``).

The labels are never shown to the bot; they are only used here to check how pure the found
languages are and how often a new line is put in the right one.

    python scripts/offline/real_languages.py path/to/real_dialogues.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict

from debilgi.language.language_clusters import english_knows, learn_languages, russian_knows


def show(language, talks, learn, indent) -> None:
    real = Counter(talks[learn[i]]["lang"] for i in language.conversations)
    habits = f", own words {', '.join(language.marks[:6])}" if language.marks else ""
    print(f"{indent}{language.name}: {len(language.conversations)} talks, "
          f"reader {language.reader}, really {dict(real.most_common())}{habits}")
    if language.parts is not None:
        for part in language.parts.languages:
            show(part, talks, learn, indent + "  ")


def main(path: str, held_out: float = 0.2, seed: int = 0) -> None:
    with open(path, encoding="utf-8") as file:
        talks = [json.loads(line) for line in file]
    order = list(range(len(talks)))
    random.Random(seed).shuffle(order)
    cut = int(len(order) * (1 - held_out))
    learn, test = order[:cut], order[cut:]
    languages = learn_languages([talks[i]["lines"] for i in learn],
                                {"ru": russian_knows, "en": english_knows})
    owner = {}
    print(f"talks heard: {len(learn)}, languages found: {len(languages.languages)}")
    for language in languages.languages:
        real = Counter(talks[learn[i]]["lang"] for i in language.conversations)
        owner[language.name] = real.most_common(1)[0][0]
        if len(language.conversations) >= 3:
            show(language, talks, learn, "  ")
    parts = defaultdict(Counter)
    lines = defaultdict(Counter)
    for i in test:
        real = talks[i]["lang"]
        for line in talks[i]["lines"]:
            path = languages.path_of_line(line)
            guess = path[0]
            if len(path) > 1:
                inner = path[1].language
                parts[real][inner if inner is None else
                            Counter(talks[learn[k]]["lang"] for k in
                                    languages[guess.language].parts[inner].conversations
                                    ).most_common(1)[0][0]] += 1
            lines[real]["unknown" if guess.language is None
                        else owner[guess.language] if owner[guess.language] != real
                        else "right"] += 1
    print(f"new lines ({len(test)} talks not heard), put in the language mostly of:")
    for real, counts in sorted(lines.items()):
        print(f"  {real}: {dict(counts.most_common())}")
    for real, counts in sorted(parts.items()):
        print(f"  inside its language, {real} lines went to the part mostly of: "
              f"{dict(counts.most_common())}")


if __name__ == "__main__":
    main(sys.argv[1])
