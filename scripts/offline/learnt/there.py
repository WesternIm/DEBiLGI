r"""Learn to tell when no answer is there (``language/whole_piece.there``).

    python scripts/offline/learnt/there.py BOOK.json.gz OUT.json.gz TAUGHT.json[@READER.json.gz] [...] \
        --held HELD.json [...] [--most N]

Each question of people is asked twice: of its lines, and of the same lines with the one that answers
taken out (and any other that has the answer in it); one of three also of lines about something else.
The best piece is right the first time or not,
and never the second. Where the readers of BOOK were taught on a set, name another reader for it that
was not (READER): on what it was taught a reader is surer than it will ever be. How often a piece is
right is counted on HELD, where one question of three is asked with no answer there.
"""

import argparse
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reader_book import examples

from debilgi.language import learnt_reader, pointed, thought_board, whole_piece

PASSES, STEP, FADE, SEEN, BINS = 6, 0.06, 0.002, 8, 12
NOT_THERE = 0.5  # to one question with an answer, so many without


def asked(book, question, lines):
    """(which line, from, to) that the bot itself would take."""
    marks = pointed.marks(question, lines, least=1)
    if not marks or not book.wants_a_piece(question):
        return None
    near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:thought_board.LINES])
    some = [lines[i] for i in near]
    found = thought_board.fitting(question, some, [marks[i] for i in near],
                                  near.index(marks.index(max(marks))), book)
    if found is None:
        return None
    a = some[found.line].find(found.text)
    return near[found.line], a, a + len(found.text)


def best_of(book, question, lines):
    """(which line, from, to), and what tells that it answers."""
    marks = pointed.marks(question, lines, least=1)
    if not marks or not book.wants_a_piece(question):
        return None
    near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:thought_board.LINES])
    some, told = [lines[i] for i in near], [marks[i] for i in near]
    ruled = [(o.line, *o.span) for o in thought_board.by_the_rules(
        question, some, near.index(marks.index(max(marks))))]
    tried = whole_piece.cut(learnt_reader.seen(question), [learnt_reader.seen(one) for one in some],
                            told, book.readers, book.edge, ruled)
    worth = {piece: sum(book.whole.get(name, 0.0) * v for name, v in ray.items())
             for piece, ray in whole_piece.rays(tried, book.asks).items()}
    if not worth:
        return None
    at, a, b = best = max(worth, key=worth.__getitem__)
    return (near[at], a, b), whole_piece.there(worth, best, tried)


def looked(book, path, most):
    """[(what tells, is it right)] with the answer there, and the same with none."""
    some = list(examples(path))
    random.Random(33).shuffle(some)
    with_it, without = [], []
    for n, (_, question, lines, at, (a, b), answer) in enumerate(some[:most]):
        if (found := best_of(book, question, lines)) is not None:
            (line, start, end), ray = found
            with_it.append((ray, line == at and 2 * (min(b, end) - max(a, start)) >= (
                b - a + end - start) / 2))
        rest = [line for i, line in enumerate(lines)
                if i != at and answer.casefold().strip(" .") not in line.casefold()]
        if len(rest) > 1 and (found := best_of(book, question, rest)) is not None:
            without.append((found[1], False))
        # and where the talk was of something else altogether
        if n % 3 == 0 and (found := best_of(book, question, some[n - 1][2])) is not None:
            without.append((found[1], False))
    return with_it, without


def likely(worth, ray):
    return 1.0 / (1.0 + math.exp(-sum(worth.get(name, 0.0) * v for name, v in ray.items())))


def teach(some):
    often = Counter(name for ray, _ in some for name in ray)
    worth, moved, mean, turns = {}, {}, {}, random.Random(1)
    for _ in range(PASSES):
        turns.shuffle(some)
        for ray, right in some:
            off = right - likely(worth, ray)
            for name, v in ray.items():
                if often[name] >= SEEN:
                    by = off * v - FADE * worth.get(name, 0.0)
                    moved[name] = moved.get(name, 1e-3) + by * by
                    worth[name] = worth.get(name, 0.0) + STEP * by / math.sqrt(moved[name])
        for name, w in worth.items():
            mean[name] = mean.get(name, 0.0) + w / PASSES
    return {name: round(w, 3) for name, w in mean.items()}


def trusted(worth, with_it, without):
    """(at least so likely, how often right), a likelier one never less."""
    less = NOT_THERE * len(with_it) / max(1, len(without))
    said = sorted([(likely(worth, ray), right, 1.0) for ray, right in with_it] + [
        (likely(worth, ray), False, less) for ray, _ in without])
    steps = []
    for i in range(BINS):
        some = said[i * len(said) // BINS:(i + 1) * len(said) // BINS]
        steps.append([round(some[0][0], 3) if i else 0.0,
                      sum(w for _, r, w in some if r) / sum(w for *_, w in some)])
    for i in range(len(steps) - 2, -1, -1):
        steps[i][1] = min(steps[i][1], steps[i + 1][1])
    return [(least, round(right, 3)) for least, right in steps]


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("book")
    ask.add_argument("out")
    ask.add_argument("taught", nargs="+")
    ask.add_argument("--held", nargs="+", required=True)
    ask.add_argument("--most", type=int, default=4000)
    given = ask.parse_args()
    book = learnt_reader._read(given.book)
    some = []
    for one in given.taught:
        path, _, other = one.partition("@")
        by = book
        if other:
            by = learnt_reader._read(other)
            by.whole, by.asks = book.whole, book.asks
        for part in looked(by, path, given.most):
            some += part
    book.there = teach(some)
    held = [looked(book, path, given.most) for path in given.held]
    book.whole_trust = trusted(book.there, [x for a, _ in held for x in a], [
        x for _, b in held for x in b])
    book.write(given.out)
    print(len(some), "looks,", len(book.there), "signs,", book.whole_trust)


if __name__ == "__main__":
    main()
