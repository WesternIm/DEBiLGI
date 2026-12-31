"""Где люди ставят запятые: учится на живых строках книг и Википедии. Запятые из строки убраны, и
каждый знак вокруг места (слово, часть речи, есть ли дело по обе стороны) тяжелеет, если запятая
там стояла, и легчает, если нет. Правил нет. Пишет books/commas.ru.json.gz: знак → вес.
    python scripts/offline/learnt/commas.py <папка с данными> books/commas.ru.json.gz"""
import collections
import gzip
import json
import math
import random
import re
import sys

from debilgi.language.commas import signs

SOURCES, EACH = ("books_ru_0", "books_ru_1", "books_ru_2", "wiki_ru_3"), 5000
PASSES, STEP, LEAST, OFTEN, FIRST = 2, .15, .1, 4, -2.0


def lines(path):
    told = []
    for row in gzip.open(path, "rt"):  # noqa: SIM115
        text = max((v for v in json.loads(row).values() if isinstance(v, str)), key=len)
        told += re.findall(r'[А-ЯЁ][^.!?\n()\[\]«»"\d]{30,160}[.!?]', text[:20000])
        if len(told) >= 3 * EACH:
            break
    random.Random(1).shuffle(told)
    return told[:EACH]


def cut(line):
    words, after = [], set()
    for piece in re.findall(r"[\w-]+|[^\w\s]", line):
        if re.match(r"\w", piece):
            words.append(piece.casefold())
        elif piece == "," and words:
            after.add(len(words))
    return words, after


def main(folder, out):
    told = [cut(s) for name in SOURCES for s in lines(f"{folder}/{name}.json.gz")]
    random.Random(2).shuffle(told)
    weight, seen = collections.defaultdict(float), collections.Counter()
    moved = collections.defaultdict(lambda: 1e-6)
    for _ in range(PASSES):
        for words, commas in told:
            last = 0
            for at in range(1, len(words)):
                here = signs(words, at, last)
                seen.update(here)
                worth = max(-30, min(30, sum(weight[s] for s in here) + FIRST))
                miss = (at in commas) - 1 / (1 + math.exp(-worth))
                if abs(miss) > .02:
                    for s in here:
                        moved[s] += miss * miss
                        weight[s] += STEP * miss / math.sqrt(moved[s])
                if at in commas:
                    last = at
    book = {s: round(w, 2) for s, w in sorted(weight.items())
            if abs(w) >= LEAST and seen[s] >= OFTEN * PASSES}
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps({"": FIRST, **book}, ensure_ascii=False).encode())
    print(len(told), len(book))


if __name__ == "__main__":
    main(*sys.argv[1:])
