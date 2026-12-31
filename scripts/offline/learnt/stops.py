"""Где кончается одно предложение и начинается другое: учится на живых соседях из книг и Википедии,
склеенных без точки. Половина строк одиночные, чтобы знал, что точка нужна не всегда. Правил нет.
Пишет books/stops.ru.json.gz: знак → вес.
    python scripts/offline/learnt/stops.py <папка с данными> books/stops.ru.json.gz"""
import collections
import gzip
import json
import math
import random
import re
import sys

from debilgi.language.stops import signs

SOURCES, EACH = ("books_ru_0", "books_ru_1", "books_ru_2", "wiki_ru_3"), 1300
PASSES, STEP, LEAST, OFTEN, FIRST = 2, .15, .1, 4, -4.0
LINE = re.compile(r'[А-ЯЁ][^.!?\n()\[\]«»"\d:;]{18,110}[.!?]')


def neighbours(path):
    told = []
    for row in gzip.open(path, "rt"):  # noqa: SIM115
        text = max((v for v in json.loads(row).values() if isinstance(v, str)), key=len)
        said = re.split(r"(?<=[.!?]) (?=[А-ЯЁ])", text[:20000])
        told += [(a, b) for a, b in zip(said, said[1:], strict=False)
                 if LINE.fullmatch(a) and LINE.fullmatch(b)]
        if len(told) >= 2 * EACH:
            break
    random.Random(1).shuffle(told)
    return told[:EACH]


def joined(pairs):
    words = [[w.casefold() for w in re.findall(r"[\w-]*\w", line)] for two in pairs for line in two]
    for n, (a, b) in enumerate(zip(words[::2], words[1::2], strict=True)):
        yield (a + b, len(a)) if n % 2 else (a if n % 4 else b, None)


def main(folder, out):
    told = [one for name in SOURCES for one in joined(neighbours(f"{folder}/{name}.json.gz"))]
    random.Random(2).shuffle(told)
    weight, seen = collections.defaultdict(float), collections.Counter()
    moved = collections.defaultdict(lambda: 1e-6)
    met = [(at == stop, signs(low, at)) for low, stop in told for at in range(2, len(low) - 1)]
    for _ in range(PASSES):
        for ends, here in met:
            seen.update(here)
            worth = max(-30, min(30, sum(weight[s] for s in here) + FIRST))
            miss = ends - 1 / (1 + math.exp(-worth))
            if abs(miss) > .02:
                for s in here:
                    moved[s] += miss * miss
                    weight[s] += STEP * miss / math.sqrt(moved[s])
    book = {s: round(w, 2) for s, w in sorted(weight.items())
            if abs(w) >= LEAST and seen[s] >= OFTEN * PASSES}
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps(book, ensure_ascii=False).encode())
    print(len(told), len(book))


if __name__ == "__main__":
    main(*sys.argv[1:])
