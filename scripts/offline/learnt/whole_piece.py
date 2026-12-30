r"""Learn what a fitting answer looks like, for the second look (``language/whole_piece.py``).

    python scripts/offline/learnt/whole_piece.py READER.json.gz OUT.json.gz TAUGHT.json [...] \
        --held HELD.json [...]

The readers of the book cut the pieces they would take; what is seen of the right ones grows, of the
others fades (a softmax over the pieces of one question, each step by what the sign has already
moved). Questions the readers themselves were taught on do not teach here: on those they are surer
than they will ever be. How often a piece is right by how sure it is, is counted on HELD.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reader_book import examples

from debilgi.language import learnt_reader, pointed, thought_board, whole_piece

PASSES, STEP, FADE, SEEN, LEAST, BINS = 4, 0.05, 0.003, 5, 0.02, 12


def looked(book, path):
    """(what is seen of each piece, which of them are right) for each question."""
    for _, question, lines, at, (a, b), _ in examples(path):
        marks = pointed.marks(question, lines, least=1)
        if not marks or max(marks) < thought_board.COVER or not book.wants_a_piece(question):
            continue
        near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:thought_board.LINES])
        some = [lines[i] for i in near]
        ruled = [(o.line, *o.span) for o in thought_board.by_the_rules(
            question, some, near.index(marks.index(max(marks))))]
        rays = whole_piece.rays(whole_piece.cut(
            learnt_reader.seen(question), [learnt_reader.seen(one) for one in some],
            [marks[i] for i in near], book.readers, book.edge, ruled), book.asks)
        yield list(rays.values()), [near[k] == at and 2 * (min(b, end) - max(a, start)) >= (
            b - a + end - start) / 2 for k, start, end in rays]


def marked(worth, rays):
    return [sum(worth.get(name, 0.0) * v for name, v in ray.items()) for ray in rays]


def shares(marks):
    top = max(marks)
    whole = [math.exp(m - top) for m in marks]
    return [m / sum(whole) for m in whole]


def teach(some):
    often = {}
    for rays, _ in some:
        for ray in rays:
            for name in ray:
                often[name] = often.get(name, 0) + 1
    worth, moved, mean = {}, {}, {}
    for turn in range(PASSES):
        random.Random(turn).shuffle(some)
        for rays, right in some:
            now = shares(marked(worth, rays))
            good = sum(p for p, r in zip(now, right, strict=True) if r) or 1e-9
            for ray, p, r in zip(rays, now, right, strict=True):
                pull = (p / good if r else 0.0) - p
                if abs(pull) < 1e-3:
                    continue
                for name, v in ray.items():
                    if often[name] >= SEEN:
                        by = pull * v - FADE * worth.get(name, 0.0)
                        moved[name] = moved.get(name, 1e-6) + by * by
                        worth[name] = worth.get(name, 0.0) + STEP * by / math.sqrt(moved[name])
        for name, w in worth.items():
            mean[name] = mean.get(name, 0.0) + w / PASSES
    return {name: round(w, 3) for name, w in mean.items() if abs(w) >= LEAST}


def trusted(worth, held):
    """(at least so sure, how often right), a surer one never less."""
    said = []
    for rays, right in held:
        now = shares(marked(worth, rays))
        best = max(range(len(now)), key=now.__getitem__)
        said.append((now[best], right[best]))
    said.sort()
    steps = []
    for i in range(BINS):
        some = said[i * len(said) // BINS:(i + 1) * len(said) // BINS]
        if some:
            steps.append([round(some[0][0], 3) if i else 0.0, sum(r for _, r in some) / len(some)])
    for i in range(len(steps) - 2, -1, -1):
        steps[i][1] = min(steps[i][1], steps[i + 1][1])
    return [(least, round(right, 3)) for least, right in steps]


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("reader")
    ask.add_argument("out")
    ask.add_argument("taught", nargs="+")
    ask.add_argument("--held", nargs="+", required=True)
    given = ask.parse_args()
    book = learnt_reader._read(given.reader)
    some = [one for path in given.taught for one in looked(book, path)
            if any(one[1]) and not all(one[1])]
    book.whole = teach(some)
    book.whole_trust = trusted(book.whole, [
        one for path in given.held for one in looked(book, path) if one[0]])
    book.write(given.out)
    print(len(some), "questions,", len(book.whole), "signs,", book.whole_trust)


if __name__ == "__main__":
    main()
