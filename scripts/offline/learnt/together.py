"""Learn from lessons how the words of a line go together: ``books/together.ru.json.gz``.

    python scripts/offline/learnt/together.py OUT.json.gz LESSONS.conllu [...] [--leave FROM TO]

A lesson is a sentence people took apart (Universal Dependencies): each word with the one it goes
with. The line is held together by what is known so far; where a word came out elsewhere, the signs
of its right tie grow and those of the wrong one fade, and what is kept is the mean over all the
way. The book there is was made of 68531 lessons of UD Russian GSD and Taiga (CC BY-SA 4.0); the
sentences themselves do not go into it. ``--leave`` keeps some of them (counted
after the shuffle) for an exam, and tells how it went.
"""

import argparse
import gzip
import json
import random
import zlib
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from debilgi.language import held_together as together
from debilgi.language.by_places import seen

PASSES, LEAST, SHORT, LONG, ROOM = 2, 1.5, 4, 22, 1 << 25


def lessons(path):
    """(the line, [(number, word, the number of the one it goes with, sort of word)])"""
    for block in Path(path).read_text("utf-8").strip().split("\n\n"):
        rows = block.split("\n")
        text = next((r[9:] for r in rows if r.startswith("# text = ")), None)
        words = [r.split("\t") for r in rows if r[:1].isdigit() and r.split("\t")[0].isdigit()]
        if text and SHORT <= len(words) <= LONG:
            yield text, [(int(w[0]), w[1].casefold(), int(w[6]), w[3]) for w in words]


def beside(line, words):
    """The number of each word of the lesson → where it stands in the line as the agent cuts it."""
    same = SequenceMatcher(None, [w[1] for w in words], line.low, autojunk=False)
    return {words[a + k][0]: b + k for a, b, size in same.get_matching_blocks()
            for k in range(size)}


def right(line, words):
    at = beside(line, words)
    return {at[n]: at.get(to, together.TOP) for n, _, to, _ in words
            if n in at and line.looks[at[n]].part != "mark" and (to == 0 or to in at)}


def teach(some):
    """Each sign is kept as a number while it learns (there are tens of millions of them); those
    worth something get their names back at the end."""
    now, whole = np.zeros(ROOM, np.float32), np.zeros(ROOM, np.float64)
    step, order = 1, random.Random(1)

    def told(line):
        names = [i for i, one in enumerate(line.looks) if one.part != "mark"]
        return {i: {j: together.signs(line, i, j) for j in (together.TOP, *names) if j != i}
                for i in names}

    def numbers(signs):
        return np.fromiter((zlib.crc32(s.encode()) % ROOM for s in signs), np.int64)

    for _ in range(PASSES):
        order.shuffle(some)
        for text, words in some:
            line, step = seen(text), step + 1
            ways = {i: {j: numbers(ss) for j, ss in to.items()} for i, to in told(line).items()}
            came = together.held({i: {j: float(now[n].sum()) for j, n in to.items()}
                                  for i, to in ways.items()})
            for i, to in right(line, words).items():
                if came[i] != to and to in ways[i]:
                    for way, by in ((ways[i][to], 1.0), (ways[i][came[i]], -1.0)):
                        np.add.at(now, way, by)
                        np.add.at(whole, way, by * step)
    mean, book = now - whole / step, {}
    for text, _ in some:
        for to in told(seen(text)).values():
            for sign in {s for ss in to.values() for s in ss}:
                w = float(mean[zlib.crc32(sign.encode()) % ROOM])
                if abs(w) >= LEAST:
                    book[sign] = round(w, 1)
    return book


def exam(book, some):
    words_, placed, good = 0, 0, 0
    for text, words in some:
        line = seen(text)
        at, came = beside(line, words), together.held(together.pulls(line, book))
        for number, _, to, sort in words:
            if sort not in {"PUNCT", "SYM"}:
                words_ += 1
                placed += number in at and at[number] in came
                good += number in at and came.get(at[number], None) == (
                    at.get(to) if to else together.TOP)
    return f"{words_} words, with a place {placed / words_:.1%}, right {good / words_:.1%}"


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("out")
    ask.add_argument("lessons", nargs="+")
    ask.add_argument("--leave", nargs=2, type=int, default=(0, 0))
    given = ask.parse_args()
    some = [one for path in given.lessons for one in lessons(path)]
    random.Random(5).shuffle(some)
    a, b = given.leave
    book = teach(some[:a] + some[b:])
    with open(given.out, "wb") as out, gzip.GzipFile("", "wb", fileobj=out, mtime=0) as told:
        told.write(json.dumps(book, ensure_ascii=False, separators=(",", ":"),
                              sort_keys=True).encode())
    print(len(some) - b + a, "lessons,", len(book), "signs")
    if b > a:
        print("exam:", exam(book, some[a:b]))


if __name__ == "__main__":
    main()
