"""Чем кончаются слова, которые говорят о деле, а чем те, что называют: сколько разных знакомых
слов живой речи и книг с таким хвостом тут и там. Хвост длиннее пишется, только если говорит
другое, чем короткий. Пишет books/tails.ru.json: хвост → [дел, всего, слово-образец].
Треть слов сперва прячется, и печатается, как хвосты угадывают их.
    python scripts/offline/learnt/tails.py books/tails.ru.json <папка с данными>"""
import collections
import glob
import gzip
import json
import random
import re
import sys

import pymorphy3

LEAST, LONGEST, ANOTHER = 8, 5, .03
_KIND = {"VERB": "v", "INFN": "v"}


def words(folder):
    met = collections.Counter()
    for name in ("talk/talk2_ru_[012]", "books_ru_0", "wiki_ru_0"):
        for path in glob.glob(f"{folder}/{name}.json.gz"):
            for line in gzip.open(path, "rt"):
                row = json.loads(line)
                met.update(re.findall(r"[а-яё]{4,}", (
                    row.get("text") or " ".join(row["turns"])).lower()))
    return met


def book(kinds):
    tails = collections.defaultdict(collections.Counter)
    for word, kind in kinds:
        for k in range(1, LONGEST + 1):
            if len(word) > k + 1:
                tails[word[-k:]][kind] += 1
    said = {t: (c["v"], sum(c.values())) for t, c in tails.items() if sum(c.values()) >= LEAST}
    return {t: v for t, v in said.items() if len(t) == 1 or t[1:] not in said or abs(
        v[0] / v[1] - said[t[1:]][0] / said[t[1:]][1]) > ANOTHER}


def share(tails, word):
    for k in range(min(LONGEST, len(word) - 2), 0, -1):
        if (told := tails.get(word[-k:])):
            return told[0] / told[1]
    return 0.0


if __name__ == "__main__":
    morph, met = pymorphy3.MorphAnalyzer(), words(sys.argv[2])

    def kind(word):
        sure = collections.Counter()
        for p in morph.parse(word):
            sure[_KIND.get(str(p.tag.POS), "o")] += p.score
        return sure.most_common(1)[0][0]

    known = sorted(w for w, c in met.items() if c >= 3 and morph.word_is_known(w))
    kinds = [(w, kind(w)) for w in known]
    random.Random(1).shuffle(kinds)
    third = len(kinds) // 3
    tried, hidden = book(kinds[third:]), kinds[:third]
    for bar in (.5, .7, .9):
        said = [k for w, k in hidden if share(tried, w) >= bar]
        print(bar, "верно", round(said.count("v") / len(said), 3), "нашёл", round(
            said.count("v") / sum(k == "v" for _, k in hidden), 3))
    best = {}
    for word, k in sorted(kinds, key=lambda x: -met[x[0]]):
        if k == "v":
            for n in range(1, LONGEST + 1):
                best.setdefault(word[-n:], word)
    tails = book(kinds)
    json.dump({t: [*v, best.get(t, "")] if v[0] else list(v) for t, v in sorted(tails.items())},
              open(sys.argv[1], "w"), ensure_ascii=False, separators=(",", ":"))
    print(len(tails))
