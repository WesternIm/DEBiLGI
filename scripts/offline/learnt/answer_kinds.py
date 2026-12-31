r"""Learn what kind of answer is waited for (``language/answer_kinds.py``).

    python scripts/offline/learnt/answer_kinds.py READER.json.gz OUT.json.gz TAUGHT.json [...]

Of every answer people gave only its outline is kept, and which word asked for it. Outlines that
answer the same words are alike, and fall into KINDS heaps by themselves; none is named.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from debilgi.language import learnt_reader
from debilgi.language.answer_kinds import head, outline

KINDS, SEEN, WIDE, TURNS = 24, 25, 12, 60


def told(path):
    for article in json.loads(Path(path).read_text("utf-8"))["data"]:
        for paragraph in article["paragraphs"]:
            for asked in paragraph["qas"]:
                yield asked["question"], asked["answers"][0]["text"]


def heaps(met):
    """Outline → which heap it fell into. ``met``: (outline, asked word) → how often."""
    often, asked = Counter(), Counter()
    for (look, word), n in met.items():
        often[look] += n
        asked[word] += n
    looks = [look for look, n in often.items() if n >= SEEN]
    words = [word for word, n in asked.items() if n >= SEEN]
    seen = np.array([[met.get((look, word), 0) for word in words] for look in looks], float)
    chance = seen.sum(1, keepdims=True) * seen.sum(0) / seen.sum()
    more = np.log(np.maximum((seen + .5) / (chance + .5), 1))
    turned, much, _ = np.linalg.svd(more, full_matrices=False)
    stand = turned[:, :WIDE] * much[:WIDE]
    stand /= np.linalg.norm(stand, axis=1, keepdims=True) + 1e-9
    weight = np.array([often[look] for look in looks], float)
    middle = stand[np.argsort(-weight, kind="stable")[:KINDS]].copy()
    for _ in range(TURNS):
        of = (stand @ middle.T).argmax(1)
        for one in range(len(middle)):
            if (of == one).any():
                to = (stand[of == one] * weight[of == one, None]).sum(0)
                middle[one] = to / (np.linalg.norm(to) + 1e-9)
    return dict(zip(looks, map(int, of), strict=True))


def main():
    reader, out, *taught = sys.argv[1:]
    asks = learnt_reader._read(reader).asks
    some = [(head(question, asks), outline(answer)) for path in taught
            for question, answer in told(path)]
    of = heaps(Counter((look, word) for word, look in some))

    def kind(look):
        words = look.split(" ")
        while words and " ".join(words) not in of:
            words.pop()
        return of[" ".join(words)] if words else KINDS  # (the last one: like nothing met)

    every, asked = [0] * (KINDS + 1), defaultdict(lambda: [0] * (KINDS + 1))
    for word, look in some:
        every[kind(look)] += 1
        asked[word][kind(look)] += 1
    with gzip.GzipFile(out, "wb", mtime=0) as book:
        book.write(json.dumps({
            "outlines": of, "every": every,
            "asked": {word: met for word, met in asked.items() if sum(met) > 1 or word in asks},
        }, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    print(len(some), "answers,", len(of), "outlines,", len(asked), "words")


if __name__ == "__main__":
    main()
