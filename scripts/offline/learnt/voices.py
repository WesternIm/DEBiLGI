r"""Learn what every sign is worth when all at the table are heard at once (``language/voices.py``).

    python scripts/offline/learnt/voices.py READER.json.gz OUT.json.gz TAUGHT.json [...]

What the reader's book says of a sign stays; learnt is only what is still got wrong with it: by the
old signs each by itself, by two of them, and by those who know other things than the line. A sign
is pulled to nothing until many questions have borne it out, so what was seen seldom weighs little.
How sure one may be then is learnt after it (``sure.py``).
"""

import gzip
import json
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import whole_piece  # noqa: F401  (it shows the way to the scripts beside it)
from reader_book import examples
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from debilgi.language import learnt_reader, pointed, thought_board, voices
from debilgi.language import whole_piece as whole

PULL, SEEN, LEAST, TURNS = 300.0, 20, 0.01, 60


def heard(book, question, lines, is_right):
    """How each of the best pieces stands by the reader's book, all that is said of it, and which
    of them are right."""
    marks = pointed.marks(question, lines, least=1)
    if not marks or not book.wants_a_piece(question):
        return None
    near = sorted(sorted(range(len(lines)), key=lambda i: -marks[i])[:thought_board.LINES])
    some = [lines[i] for i in near]
    ruled = [(o.line, *o.span) for o in thought_board.by_the_rules(
        question, some, near.index(marks.index(max(marks))))]
    seen = [learnt_reader.seen(one) for one in some]
    tried = whole.cut(learnt_reader.seen(question), seen, [marks[i] for i in near],
                      book.readers, book.edge, ruled)
    rays, asked = whole.rays(tried, book.asks), voices.Asked(tried.question, seen, book.asks)
    marks = {piece: sum(book.whole.get(name, 0.0) * v for name, v in ray.items())
             for piece, ray in rays.items()}
    best = [piece for piece, m in marks.items() if m > max(marks.values()) - whole._BEHIND]
    told, right = [], [is_right(near[at], a, b) for at, a, b in best]
    if not any(right) or all(right):
        return None
    for piece in best:
        at, a, b = piece
        said = [(sys.intern(name), v)
                for name, v in whole.said_of(asked, rays[piece], at, some[at][a:b])]
        told.append((marks[piece] + sum(book.both.get(name, 0.0) for name, _ in said), said))
    return told, right


def lessons(some):
    reader, path = some
    book, told = learnt_reader._read(reader), []
    for _, question, lines, at, (a, b), _ in examples(path):
        one = heard(book, question, lines, lambda k, start, end, at=at, a=a, b=b: k == at and (
            2 * (min(b, end) - max(a, start)) >= (b - a + end - start) / 2))
        if one:
            told.append(one)
    return told


def learnt(some):
    met = Counter(name for told, _ in some for name in {n for _, said in told for n, _ in said})
    names = [name for name, n in met.items() if n >= SEEN]
    at = {name: i for i, name in enumerate(names)}
    rows, cols, much, of, stands, right = [], [], [], [], [], []
    for n, (told, good) in enumerate(some):
        for (mark, said), is_right in zip(told, good, strict=True):
            for name, v in said:
                if name in at:
                    rows.append(len(of))
                    cols.append(at[name])
                    much.append(v)
            of.append(n)
            stands.append(mark)
            right.append(float(is_right))
    seen = csr_matrix((much, (rows, cols)), (len(of), len(names)))
    of, stands, right = np.array(of), np.array(stands), np.array(right)
    starts = np.r_[0, np.flatnonzero(np.diff(of)) + 1]

    def off(worth):
        marks = stands + seen @ worth
        shares = np.exp(marks - np.maximum.reduceat(marks, starts)[of])
        whole_, good = np.bincount(of, shares), np.bincount(of, shares * right)
        pull = shares / whole_[of] - shares * right / good[of]
        return (np.log(whole_ / good).sum() + PULL / 2 * worth @ worth,
                seen.T @ pull + PULL * worth)

    found = minimize(off, np.zeros(len(names)), jac=True, method="L-BFGS-B",
                     options={"maxiter": TURNS}).x
    return {name: round(float(w), 3) for name, w in sorted(zip(names, found, strict=True))
            if abs(w) >= LEAST}


def main():
    reader, out, *taught = sys.argv[1:]
    with Pool(4) as hands:
        some = [one for part in hands.imap(lessons, [(reader, path) for path in taught])
                for one in part]
    worth = learnt(some)
    with gzip.GzipFile(out, "wb", mtime=0) as told:
        told.write(json.dumps({"signs": worth, "sure": {}}, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8"))
    print(len(some), "questions,", len(worth), "signs")


if __name__ == "__main__":
    main()
