r"""Learn what every sign is worth when all at the table are heard at once (``language/voices.py``).

    python scripts/offline/learnt/voices.py READER.json.gz OUT_READER.json.gz OUT.json.gz TAUGHT.json [...]

First what is seen of a piece is weighed, each sign by itself (OUT_READER, ``Book.whole``). Then of
the best pieces it is learnt what is still got wrong: by the same signs, by two of them, and by
those who know other things than the line (OUT). A sign is pulled to nothing until many questions
have borne it out, so what was seen seldom weighs little. TAUGHT must be texts the readers were not
taught on: of those they are surer than they will ever be. How sure one may be is learnt after it
(``there.py``, ``sure.py``).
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

from debilgi.language import answer_kinds, learnt_reader, pointed, thought_board, voices
from debilgi.language import whole_piece as whole

FIRST, SECOND = (10.0, 10, 60), (150.0, 20, 45)  # (pull to nothing, seen so often, turns)
LEAST_WHOLE, LEAST = 0.002, 0.005


def heard(book, question, lines, answer, is_right):
    """Of each piece: what is seen of it, what else is said of it, and is it right."""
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
    right = [is_right(near[at], a, b) for at, a, b in rays]
    if not any(right) or all(right):
        return None
    told, but = [], answer_kinds.kind(answer)
    for (at, a, b), ray in rays.items():
        more = [(sys.intern(name), v) for name, v in whole.said_of(asked, ray, at, some[at], a, b)
                if name not in ray]
        # (his own answer does not tell him what is waited for)
        ray = {name: v for name, v in ray.items() if not name.startswith("w|")}
        ray.update(answer_kinds.signs(tried.waited, some[at][a:b], but))
        told.append(([(sys.intern(name), v) for name, v in ray.items()], more))
    return told, right


def lessons(some):
    reader, path = some
    book, told = learnt_reader._read(reader), []
    for _, question, lines, at, (a, b), answer in examples(path):
        one = heard(book, question, lines, answer, lambda k, start, end, at=at, a=a, b=b: (
            k == at and 2 * (min(b, end) - max(a, start)) >= (b - a + end - start) / 2))
        if one:
            told.append(one)
    return told


def learnt(some, stands, how):
    """What each sign is worth on top of where the pieces stand already."""
    pull_, seen_, turns = how
    met = Counter(name for told, _ in some for name in {n for said in told for n, _ in said})
    names = [name for name, n in met.items() if n >= seen_]
    at = {name: i for i, name in enumerate(names)}
    rows, cols, much, of, right = [], [], [], [], []
    for n, (told, good) in enumerate(some):
        for said, is_right in zip(told, good, strict=True):
            for name, v in said:
                if name in at:
                    rows.append(len(of))
                    cols.append(at[name])
                    much.append(v)
            of.append(n)
            right.append(float(is_right))
    seen = csr_matrix((much, (rows, cols)), (len(of), len(names)))
    of, stands, right = np.array(of), np.array(stands), np.array(right)
    starts = np.r_[0, np.flatnonzero(np.diff(of)) + 1]

    def off(worth):
        marks = stands + seen @ worth
        shares = np.exp(marks - np.maximum.reduceat(marks, starts)[of])
        whole_, good = np.bincount(of, shares), np.bincount(of, shares * right)
        pull = shares / whole_[of] - shares * right / good[of]
        return (np.log(whole_ / good).sum() + pull_ / 2 * worth @ worth,
                seen.T @ pull + pull_ * worth)

    found = minimize(off, np.zeros(len(names)), jac=True, method="L-BFGS-B",
                     options={"maxiter": turns}).x
    return dict(zip(names, map(float, found), strict=True))


def kept(worth, least):
    return {name: round(w, 3) for name, w in sorted(worth.items()) if abs(w) >= least}


def main():
    reader, out_reader, out, *taught = sys.argv[1:]
    with Pool(4) as hands:
        some = [one for part in hands.imap(lessons, [(reader, path) for path in taught])
                for one in part]
    first = learnt([([ray for ray, _ in told], right) for told, right in some],
                   [0.0] * sum(len(right) for _, right in some), FIRST)
    best, stands = [], []
    for told, right in some:
        marks = [sum(first.get(name, 0.0) * v for name, v in ray) for ray, _ in told]
        near = [i for i, mark in enumerate(marks) if mark > max(marks) - whole._BEHIND]
        good = [right[i] for i in near]
        if any(good) and not all(good):
            best.append(([told[i][0] + told[i][1] for i in near], good))
            stands += [marks[i] for i in near]
    second = learnt(best, stands, SECOND)
    book = learnt_reader._read(reader)
    book.whole, book.both, book.there, book.whole_trust = kept(first, LEAST_WHOLE), {}, {}, []
    book.write(out_reader)
    with gzip.GzipFile(out, "wb", mtime=0) as told:
        told.write(json.dumps({"signs": kept(second, LEAST), "sure": {}}, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8"))
    print(len(some), "questions,", len(book.whole), "signs,", len(second), "more")


if __name__ == "__main__":
    main()
