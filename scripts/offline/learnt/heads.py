r"""Learn what the places in the head of an article mean (``language/voices.py``).

    python scripts/offline/learnt/heads.py OUT.json ARTICLES.json.gz [...]

«Пётр Иванов (3 мая 1863, Тверь — 1944, Париж) — художник» says when he was born with no word for
it. The article itself tells it once more, further down: «родился в 1863 году». So for every year
that stands on one side of the dash in the bracket, the doings are counted beside which the same
year stands in the text below; and for every doing, in how many of its years it goes with that side.
No doing is named here, and what each side means comes out of the counts.
"""

import gzip
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

import whole_piece  # noqa: F401  (it shows the way to the scripts beside it)

from debilgi.language import voices
from debilgi.language.morphology import DEFAULT_MORPHOLOGY

_YEAR = re.compile(r"(?<!\d)(1\d{3}|20\d\d)(?!\d)")
_WORD = re.compile(r"[^\W\d_]{3,}")
_LINE = re.compile(r"(?<=[.!?])\s+|\n")
_DOES = {"verb", "participle", "gerund", "short_participle"}
SEEN, SHARE = 8, 0.5  # so often met with the place, and in such a part of all its years


@lru_cache(maxsize=1 << 18)
def doing(word):
    read = DEFAULT_MORPHOLOGY.parse_word(word)[:1]
    return read[0].lemma if read and read[0].part_of_speech in _DOES else None


def counted(path):
    met, every = Counter(), Counter()
    with gzip.open(path, "rt", encoding="utf-8") as told:
        for row in told:
            text = json.loads(row)["text"]
            head = voices.head(text[:600])
            if head is None:
                continue
            start, dash, end = head
            sides = {year: "after" for year in _YEAR.findall(text[dash:end])[:1]}
            sides.update({year: "before" for year in _YEAR.findall(text[start:dash])[-1:]})
            if len(sides) < 2:
                continue
            for line in _LINE.split(text[end:end + 20000]):
                years = list(_YEAR.finditer(line))
                if len(years) != 1 or len(line) > 250:
                    continue
                at = years[0].start()
                near = min(((abs(w.start() - at), does) for w in _WORD.finditer(line)
                            if (does := doing(w[0].lower()))), default=None)
                if near:
                    every[near[1]] += 1
                    met[sides.get(years[0][0], "-"), near[1]] += 1
    return met, every


def main():
    out, *paths = sys.argv[1:]
    met, every = Counter(), Counter()
    with Pool(2) as hands:
        for some, all_ in hands.imap(counted, paths):
            met += some
            every += all_
    found = {does: [side, n] for (side, does), n in sorted(met.items())
             if side != "-" and n >= SEEN and n >= SHARE * every[does]}
    with open(out, "w", encoding="utf-8") as told:
        json.dump(found, told, ensure_ascii=False, indent=0, sort_keys=True)
    print({does: (side, met[side, does], every[does]) for does, (side, _) in found.items()})


if __name__ == "__main__":
    main()
