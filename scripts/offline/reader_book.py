"""Teach the reader by questions people asked about texts: ``books/book.reader.json.gz``.

    python scripts/offline/reader_book.py QUESTIONS.json OUT.json.gz [--part N --of M] [--leave FILE]

QUESTIONS.json is any set in the SQuAD form (articles → paragraphs → questions with the place of the
answer), in any language. The answers themselves do not go into the book, only what each ray is
worth. How far an agreement can be trusted is counted on articles the readers were not taught by:
the articles are parted in ``FOLDS``, and ``--part`` counts one of them (they may run side by side,
each writes OUT.partN); a run without ``--part`` teaches on all and gathers the counts. ``--leave``
names the articles (their numbers) kept for an exam.
"""

import argparse
import dataclasses
import json
import math
import os
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

FOLDS, TIMES = 4, 3
SURER = 0.8  # a reader is sure where it is further ahead than in so many of its answers

def examples(path):
    """(article, question, lines, which line, (from, to) in it, the answer)"""
    from debilgi.language.same_marks import without_accents
    from debilgi.language.unread_parts import sentences_of

    for number, article in enumerate(json.loads(Path(path).read_text("utf-8"))["data"]):
        for paragraph in article["paragraphs"]:
            text = without_accents(paragraph["context"])  # (as every line is heard in a talk)
            pieces, to = [], 0  # (parted as what is told in a talk is: «В. П. Мишин» is one name)
            for line in sentences_of(text):
                if (a := text.find(line, to)) >= 0:
                    pieces.append((a, line))
                    to = a + len(line)
            for asked in paragraph["qas"]:
                told = asked["answers"][0]
                start, text_ = told["answer_start"], paragraph["context"]
                if start < 0 or text_[start:start + len(told["text"])] != told["text"]:
                    raise ValueError(f"the key stands elsewhere in the text: {told['text']!r}")
                a = len(without_accents(paragraph["context"][:told["answer_start"]]))
                b = a + len(without_accents(told["text"]))
                at = next((k for k, (start, line) in enumerate(pieces)
                           if start <= a < start + len(line)), None)
                if at is not None:
                    start = pieces[at][0]
                    yield (number, without_accents(asked["question"]),
                           [line for _, line in pieces], at,
                           (a - start, min(b - start, len(pieces[at][1]))), told["text"])


def teach(some):
    from debilgi.language import learnt_reader as lr

    seen = []
    for _, question, lines, k, (a, b), _ in some:
        told = [lr.seen(line) for line in lines]
        answer = {n for n, (x, y) in enumerate(told[k].spans) if x < b and y > a
                  and told[k].says(n)}
        if answer:
            seen.append((lr.seen(question), told, k, answer))
    asks = lr.asking([one[0] for one in seen], list({
        line.text: line for one in seen for line in one[1]}.values()))
    readers = {}
    for eyes in lr.EYES:
        taught = lr.Taught(eyes, asks)
        for _ in range(TIMES):
            for question, told, k, answer in seen:
                taught.see(question, told, {(k, n) for n in answer})
        readers[eyes] = taught.done(least=0.002)
    pieces = [(question, told[k], answer) for question, told, k, answer in seen]
    return lr.Book(readers, lr.taught_edge(pieces, asks), asks=asks,
                   usual=lr.usual_length(pieces, asks), from_asks=True)


@lru_cache(maxsize=None)
def kept(line):
    """What memory would keep of a line told."""
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.soundness import sound

    return sound(read_thoughts(line, perspective="user"), line)


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("questions")
    ask.add_argument("out")
    ask.add_argument("--part", type=int)
    ask.add_argument("--leave")
    given = ask.parse_args()
    # (read as the bot reads where the board is in use; with nothing on, memory keeps nothing)
    os.environ["DEBILGI_THOUGHT"] = "all"
    from debilgi.config import apply_thought_profile

    apply_thought_profile()
    from debilgi.language import learnt_reader, pointed
    from debilgi.language import thought_board as tb

    left = set(json.loads(Path(given.leave).read_text())) if given.leave else set()
    every = [e for e in examples(given.questions) if e[0] not in left]
    articles = sorted({e[0] for e in every})
    random.Random(1).shuffle(articles)
    every_way = every[:]
    random.Random(2).shuffle(every_way)
    if given.part is None:
        book = teach(every_way)
        groups = [([tb.Offer(*o) for o in offers], right) for part in range(FOLDS)
                  for offers, right in json.loads(Path(f"{given.out}.part{part}").read_text())]
        for eyes in learnt_reader.EYES:
            ahead = sorted(o.ahead for offers, _ in groups for o in offers if o.by == eyes)
            book.sure[eyes] = round(ahead[int(SURER * len(ahead))], 4)
        trust = Counter((tb.who([dataclasses.replace(
            o, sure=o.ahead >= book.sure.get(o.by, math.inf)) for o in offers]), right)
            for offers, right in groups)
        book.trust = {who: (trust[who, True], trust[who, True] + trust[who, False])
                      for who in sorted({who for who, _ in trust})}
        book.write(given.out)
        print(json.dumps(book.trust, ensure_ascii=False, indent=1))
        return
    away = set(articles[given.part::FOLDS])
    book = teach([e for e in every_way if e[0] not in away])
    learnt_reader.book = lambda: book
    counted = []
    for number, question, lines, k, (a, b), _ in every:
        if number not in away:
            continue
        near = pointed.best(question, lines)
        found = tb.offers(question, lines, near[0] if near else None,
                          [t for line in lines for t in kept(line)])
        for group in tb.agreed(found):
            said = tb.spoken(group)
            x, y = said.span
            # (a piece that says much more than was asked, or a scrap of it, is no answer)
            right = said.line == k and 2 * (min(b, y) - max(a, x)) >= (b - a + y - x) / 2
            counted.append(([[o.by, o.line, o.span, o.ahead] for o in group], right))
    Path(f"{given.out}.part{given.part}").write_text(
        json.dumps(counted, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
