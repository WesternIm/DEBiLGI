"""What each tie of a line is: who does it, what is done, when, whose (``held_together`` only says
that two words go together).

    python scripts/offline/learnt/tie_names.py OUT LESSONS.conllu ... [--exam LESSONS.conllu]

The lessons are sentences people took apart (Universal Dependencies), and the names are theirs: no
name is written here. Each sign of a tie speaks for every name; where the wrong name came out the
signs of the right one grew and those of the wrong one faded. No layers, every weight can be read.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from debilgi.language import held_together as together
from debilgi.language.by_places import seen

ROOM, PASSES, OFTEN = 1 << 21, 3, 300


def lessons(path, longest=50):
    for block in Path(path).read_text("utf-8").strip().split("\n\n"):
        rows = block.split("\n")
        text = next((r[9:] for r in rows if r.startswith("# text = ")), None)
        words = [r.split("\t") for r in rows if r[:1].isdigit() and r.split("\t")[0].isdigit()]
        if text and 3 <= len(words) <= longest:
            yield text, [(int(w[0]), w[1].casefold(), int(w[6]), w[3], w[7]) for w in words]


def asked(text, words):
    """[(numbers of the signs, name)] of the ties people drew."""
    sys.path.insert(0, str(Path(__file__).parent))
    from together import beside

    line = seen(text)
    at, look = beside(line, words), together._Seen(line)
    for n, _, to, _, name in words:
        if n in at and line.looks[at[n]].part != "mark" and (to == 0 or to in at):
            yield numbers(together.signs(line, at[n], at[to] if to else together.TOP, look)), name


def numbers(signs):
    return np.fromiter((zlib.crc32(s.encode()) % ROOM for s in signs), np.int64)


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("out")
    ask.add_argument("lessons", nargs="+")
    ask.add_argument("--exam")
    ask.add_argument("--most", type=int, default=30000)
    given, start = ask.parse_args(), time.time()
    some = [one for path in given.lessons for one in lessons(path)]
    random.Random(5).shuffle(some)
    some = [x for one in some[:given.most] for x in asked(*one)]
    often = Counter(name for _, name in some)
    plain = lambda name: name if often[name] >= OFTEN else name.split(":")[0]
    names = sorted({plain(name) for name in often})
    of = {name: i for i, name in enumerate(names)}
    now, whole, step = np.zeros((ROOM, len(names)), np.float32), np.zeros((ROOM, len(names)), np.float32), 0
    print(len(some), "ties", len(names), "names", round(time.time() - start), "s", flush=True)
    for turn in range(PASSES):
        random.Random(turn).shuffle(some)
        for way, name in some:
            step += 1
            right, came = of[plain(name)], int(now[way].sum(0).argmax())
            if came != right:
                now[way, right] += 1
                now[way, came] -= 1
                whole[way, right] += step
                whole[way, came] -= step
        print("pass", turn, round(time.time() - start), "s", flush=True)
    mean = now - whole / step
    np.savez_compressed(given.out, names=np.array(names), weights=np.clip(np.round(mean * 8), -127, 127).astype(np.int8))
    if given.exam:
        hit, all_ = Counter(), Counter()
        said = Counter()
        for one in lessons(given.exam):
            for way, name in asked(*one):
                name, came = plain(name) if plain(name) in of else name.split(":")[0], names[int(mean[way].sum(0).argmax())]
                a, b = name.split(":")[0] if ":pass" not in name else name, came.split(":")[0] if ":pass" not in came else came
                all_[a] += 1; said[b] += 1; hit[a] += a == b
        print("exam", sum(all_.values()), f"right {sum(hit.values()) / sum(all_.values()):.1%}")
        for n, k in all_.most_common(22):
            print(f"  {n}: found {hit[n] / k:.0%} of {k}, right {hit[n] / max(1, said[n]):.0%} of said")


if __name__ == "__main__":
    main()
