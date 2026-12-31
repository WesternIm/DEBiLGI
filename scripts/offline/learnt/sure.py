r"""Learn how sure one may be once all at the table were heard (``language/voices.sure``).

    python scripts/offline/learnt/sure.py READER.json.gz NETWORK.json.gz TAUGHT.json [...]

Each question is asked of its lines, of the same lines without the one that answers, of the same
lines with only the answer cut out of its own (the line is the right one, and what was asked is not
in it), and one of three of lines about something else (as in ``there.py``). A look with no answer
counts for less, else he grows timid where he is right. TAUGHT must be questions the network was not
taught on: of those it is surer than it will ever be. NETWORK is what ``language/voices.py`` reads,
and is written anew with it.
"""

import gzip
import json
import os
import sys
from collections import Counter

import numpy as np
import there as looks
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from debilgi.language import learnt_reader, voices, whole_piece

PULL, SEEN, LEAST, WITHOUT = 3.0, 15, 0.005, 0.5


def best_of(book, question, lines):
    """The same as in ``there.py``, by what all at the table say."""
    told = []

    def heard(marks, best, tried):
        told.append(first(marks, best, tried))
        return told[-1]

    first, whole_piece.there = whole_piece.there, heard
    try:
        found = looks.asked(book, question, lines)
    finally:
        whole_piece.there = first
    return found and (found, told[-1])


def cut_out(book, path):
    told = []
    for _, question, lines, at, (a, b), answer in looks.examples(path):
        gone = answer.casefold().strip(" .")
        rest = [" ".join((line[:a] + line[b:]).split()) if i == at else line
                for i, line in enumerate(lines) if i == at or gone not in line.casefold()]
        if (found := best_of(book, question, rest)) is not None:
            told.append((found[1], False))
    return told


def learnt(some):
    often = Counter(name for ray, *_ in some for name in ray)
    names = [name for name, n in often.items() if n >= SEEN]
    at = {name: i for i, name in enumerate(names)}
    rows, cols, much = zip(*((n, at[name], v) for n, (ray, *_) in enumerate(some)
                             for name, v in ray.items() if name in at), strict=True)
    seen = csr_matrix((much, (rows, cols)), (len(some), len(names)))
    right = np.array([float(r) for _, r, _ in some])
    much_ = np.array([w for *_, w in some])

    def off(worth):
        says = seen @ worth
        return (np.logaddexp(0, -says) @ (right * much_)
                + np.logaddexp(0, says) @ ((1 - right) * much_)
                + PULL / 2 * worth @ worth,
                seen.T @ ((1 / (1 + np.exp(-says)) - right) * much_) + PULL * worth)

    found = minimize(off, np.zeros(len(names)), jac=True, method="L-BFGS-B").x
    return {name: round(float(w), 3) for name, w in zip(names, found, strict=True)
            if abs(w) >= LEAST}


def main():
    reader, network, *taught = sys.argv[1:]
    os.environ.update(DEBILGI_THOUGHT="all", DEBILGI_THOUGHT_BOARD="1",
                      DEBILGI_THOUGHT_NETWORK="1")
    with gzip.open(network, "rt", encoding="utf-8") as told:
        book_of_all = json.load(told)
    voices._network = lambda: book_of_all
    looks.best_of = best_of
    book, some = learnt_reader._read(reader), []
    for path in taught:
        with_it, without = looks.looked(book, path, 10 ** 9)
        some += [(*one, 1.0) for one in with_it]
        some += [(*one, WITHOUT) for one in without + cut_out(book, path)]
    book_of_all["sure"] = learnt(some)
    with gzip.GzipFile(network, "wb", mtime=0) as told:
        told.write(json.dumps(book_of_all, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8"))
    print(len(some), "looks,", len(book_of_all["sure"]), "signs")


if __name__ == "__main__":
    main()
