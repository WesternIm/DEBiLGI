"""Count which word of a text is asked for by which word of a question: ``books/said_for.ru.json``.

    python scripts/offline/learnt/said_for.py OUT.json QUESTIONS.json [...]

A person asks «когда умер», the line that answers says «скончался». Over many questions beside the
lines that answer them each word of a question is shared out among the words of its line, the more
to those it was shared to before (Brown 1993, the first model): what goes for what comes out by
itself. A pair is kept when it was needed (the line had not the word itself) in several places.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reader_book import examples

from debilgi.language import pointed

TURNS, SEEN, PLACES, LEAST, DOUBT = 6, 3, 3, 1.5, 2.0


def pairs(paths):
    """(where, words of the question, words of the line that answers it)"""
    for path in paths:
        for number, question, lines, at, _, _ in examples(path):
            asked, told = set(pointed.words_of(question)), set(pointed.words_of(lines[at]))
            if asked and told:
                yield (path, number), sorted(asked), sorted(told)


def count(some):
    asked = Counter(w for _, q, _ in some for w in q)
    told = Counter(w for _, _, line in some for w in line)
    beside = [(where, [w for w in q if asked[w] >= SEEN],
               ["", *(w for w in line if told[w] >= SEEN)]) for where, q, line in some]
    goes = defaultdict(dict)  # word of a line ("" for none of them) → word of a question → share
    for _, q, line in beside:
        for word in line:
            goes[word].update(dict.fromkeys(q, 1.0))
    for _ in range(TURNS):
        new = defaultdict(lambda: defaultdict(float))
        for _, q, line in beside:
            for w in q:
                whole = sum(goes[x].get(w, 0.0) for x in line) or 1.0
                for x in line:
                    new[x][w] += goes[x].get(w, 0.0) / whole
        goes = {x: {w: n / (sum(to.values()) + (DOUBT if x else 0.0)) for w, n in to.items()}
                for x, to in new.items()}
    every = sum(asked.values())

    def worth(x, w):
        """How much oftener than anywhere the word is asked beside this one (a logarithm)."""
        return math.log(max(goes[x].get(w, 0.0) * every / asked[w], 1e-9))

    where = defaultdict(set)
    for place, q, line in beside:
        for w in set(q) - set(line):
            best = max(line[1:], key=lambda x: worth(x, w), default=None)
            if best is not None and not best[0].isdigit() and worth(best, w) >= LEAST:
                where[best, w].add(place)
    book = defaultdict(dict)
    for (x, w), places in sorted(where.items()):
        if len(places) >= PLACES:
            book[x][w] = round(worth(x, w), 2)
    return book


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("out")
    ask.add_argument("questions", nargs="+")
    given = ask.parse_args()
    book = count(list(pairs(given.questions)))
    Path(given.out).write_text(json.dumps(book, ensure_ascii=False, indent=0), "utf-8")
    print(len(book), "words,", sum(map(len, book.values())), "pairs")


if __name__ == "__main__":
    main()
