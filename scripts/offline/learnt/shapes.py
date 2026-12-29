"""Learn what the lines of a text are from texts their authors marked: ``books/shapes.ru.json.gz``.

    python scripts/offline/learnt/shapes.py OUT.json.gz KIND:FILE.json.gz:FROM:TO [...] [--exam ...]

KIND says how the author's marks are written: ``science`` (markdown and $…$), ``code`` ([code]),
``wiki`` (a heading keeps a space after it, an item one before), ``marked`` (as ``science``, with
the marks left on, for people do write them). Else the marks are taken off, and the line is guessed
by how it looks; where the guess was wrong, the signs of the right shape grow and those of the wrong
one fade. Code is given with its indents and without them, and code and text once more with the
alphabet hidden, so that the drawing of a line has to be enough. The second look learns from first
guesses made by one who had not seen those texts. No text goes into the book.
"""

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

from debilgi.language import shapes as of

PASSES, LEAST, OFTEN, LINES = 4, 0.5, 5, {"science": 150, "code": 60, "wiki": 60, "marked": 150}


def science(text, keep=False):
    block = False
    for line in text.split("\n"):
        whole, bare, shape = line.rstrip(), line.strip(), "text"
        if bare.startswith("$$"):
            block ^= bare.count("$$") == 1
            shape = "formula"
        elif block:
            shape = "formula"
        elif re.match(r"#{1,6}\s", bare):
            bare, shape = re.sub(r"^#+\s+", "", bare), "head"
        elif re.match(r"[-*•]\s", bare):
            bare, shape = re.sub(r"^[-*•]\s+", "", bare), "item"
        elif bare.startswith("|"):
            if re.fullmatch(r"[|\s:\-]+", bare):
                continue
            bare, shape = re.sub(r"\s*\|\s*", "  ", bare).strip(), "table"
        elif re.match(r"\d+[.)]\s", bare):
            shape = "item"
        yield whole if keep else bare.replace("**", "").replace("$", "").strip(), shape


def with_marks(text):
    return science(text, keep=True)


def code(text):
    inside = False
    for line in text.split("\n"):
        for part in re.split(r"(\[/?code\])", line):
            if part in {"[code]", "[/code]"}:
                inside = part == "[code]"
            elif part.strip() or part == line:
                yield part.rstrip(), "code" if inside else "text"


def wiki(text):
    lines = text.split("\n")
    for i, line in enumerate(lines):
        bare = line.strip()
        head = (line.endswith(" ") and not line.startswith(" ") and 0 < len(bare) < 80
                and bare[-1] not in ".,;:" and (i == 0 or not lines[i - 1].strip()))
        yield bare, "head" if head else "item" if line.startswith(" ") else "text"


KINDS = {"science": science, "code": code, "wiki": wiki, "marked": with_marks}


def marked(job):
    """[[(signs, shape)] of a text]"""
    kind, path, start, stop = job.split(":")
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as told:
        for row in islice(told, int(start), int(stop)):
            text = (one := json.loads(row)).get("text") or one["a"]
            lines = list(islice(KINDS[kind](text),
                                LINES[kind]))
            if kind != "code" and not {"head", "item", "table"} & {s for t, s in lines if t}:
                continue
            for bare in (False, True) if kind == "code" else (False,):
                read = [t.strip() if bare else t for t, _ in lines]
                seen = [(of.signs(read, i), s) for i, (_, s) in enumerate(lines)]
                out.append([one for one in seen if one[0]])
    return kind, out


def teach(some):
    some = list(some)
    now, whole, step, order = defaultdict(float), defaultdict(float), 1, random.Random(4)
    # (a word that opens a few lines only is somebody's own, and tells nothing of the next text)
    met = Counter(s for found, _ in some for s in found if s.startswith("opens "))
    some = [([s for s in found if met.get(s, OFTEN) >= OFTEN], shape) for found, shape in some]
    for _ in range(PASSES):
        order.shuffle(some)
        for found, shape in some:
            step += 1
            if (guess := of.best(now, found)) != shape:
                for name, up in ((shape, 1.0), (guess, -1.0)):
                    for sign in found:
                        now[key := f"{name} {sign}"] += up
                        whole[key] += up * step
    return {k: round(v - whole[k] / step, 2) for k, v in now.items()
            if abs(v - whole[k] / step) >= LEAST}


def first_look(texts):
    lines = [one for text in texts for one in text]
    return teach(lines + [(of.unlettered(f), s) for f, s in lines if s in {"code", "text"}])


def looked_again(texts, first):
    for text in texts:
        told = [of.best(first, found) for found, _ in text]
        yield [(of.around(found, told, i), s) for i, (found, s) in enumerate(text)]


def _guessed(pair):
    others, some = pair
    return [one for text in looked_again(some, first_look(others)) for one in text]


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("out")
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--exam", nargs="*", default=[])
    said = ask.parse_args()
    with Pool(4) as hands:
        read = hands.map(marked, [*said.texts, *said.exam], 1)
        texts = [t for _, some in read[:len(said.texts)] for t in some]
        random.Random(1).shuffle(texts)
        one, two = texts[::2], texts[1::2]
        all_of_it = hands.apply_async(first_look, (texts,))
        again = [x for part in hands.map(_guessed, [(one, two), (two, one)], 1) for x in part]
        first = all_of_it.get()
    book = first, teach(again)
    with gzip.open(Path(said.out), "wt", encoding="utf-8") as out:
        json.dump(book, out, ensure_ascii=False, separators=(",", ":"))
    print(sum(map(len, texts)), "lines", *map(len, book))
    for kind, some in read[len(said.texts):]:
        told = Counter((s, of.best(book[1], f)) for t in looked_again(some, first) for f, s in t)
        print(kind, "right", round(100 * sum(n for (a, b), n in told.items() if a == b)
                                   / told.total(), 1),
              {s: (n := sum(v for (a, _), v in told.items() if a == s),
                   round(100 * told[s, s] / n)) for s in of.SHAPES if any(a == s for a, _ in told)})


if __name__ == "__main__":
    main()
