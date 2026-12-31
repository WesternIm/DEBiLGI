r"""Learn what sort of thing a name is (``language/sorts.py``): ``books/sorts.ru.json.gz``.

    python scripts/offline/learnt/sorts.py count OUT.json TEXTS.json.gz [...]
    python scripts/offline/learnt/sorts.py book OUT.json.gz COUNTED.json [...]

``count`` goes through texts and writes down which thing stands right before a name in the same form
(«город Орёл»), and what a name is said to be («Орёл — город», «такие города, как Орёл»). ``book``
joins such counts and keeps names met more than once.
"""

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.sorts import NAME, a_thing, name_of

BESIDE = re.compile(rf"(?<!\w)([а-яё]{{3,}}) [«\"]?({NAME})(?!\w)")
SAID = re.compile(rf"(?:^|[.!?\n] ?)({NAME})(?: \([^)]{{0,120}}\))?,? [—–-] (?:это )?"
                  r"((?:[а-яё-]+ ){0,4}[а-яё]+)")
SUCH = re.compile(rf"([а-яё]{{3,}}),? как (?:и )?({NAME}(?:(?:, | и ){NAME})*)")
LEAST, KEPT = 2, 4


@lru_cache(1 << 17)
def forms(word):
    return frozenset(r.case for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.case)


def count(texts):
    met = defaultdict(Counter)
    for path in texts:
        for row in gzip.open(path, "rt", encoding="utf-8"):
            text = max((v for v in json.loads(row).values() if isinstance(v, str)), key=len,
                       default="").replace("\u0301", "")
            for sort, name in BESIDE.findall(text):
                # («король Франции» says nothing of what Франция is: whose stands in its own form)
                same = forms(sort)
                own = forms(name.split()[0].split("-")[0].casefold())
                if (thing := a_thing(sort)) and "genitive" not in same and (not own or own & same):
                    met[name_of(name)][thing] += 1
            for name, said in SAID.findall(text):
                if thing := next(filter(None, map(a_thing, said.split())), ""):
                    met[name_of(name)][thing] += 3
            for sort, names in SUCH.findall(text):
                if thing := a_thing(sort):
                    for name in re.findall(NAME, names):
                        met[name_of(name)][thing] += 1
    return met


def main():
    what, out, *rest = sys.argv[1:]
    if what == "count":
        with open(out, "w", encoding="utf-8") as told:
            json.dump(count(rest), told, ensure_ascii=False)
        return
    counted = (json.load(open(path, encoding="utf-8")) for path in rest)
    met = defaultdict(Counter)
    for part in counted:
        for name, sorts in part.items():
            met[name].update(sorts)
    book = {name: {sort: round(n / total, 2) for sort, n in sorts.most_common(KEPT)}
            for name, sorts in sorted(met.items()) if (total := sum(sorts.values())) >= LEAST}
    with open(out, "wb") as told, gzip.GzipFile("", "wb", fileobj=told, mtime=0) as shut:
        shut.write(json.dumps(book, ensure_ascii=False,
                              separators=(",", ":")).encode())
    print(len(book), "names")


if __name__ == "__main__":
    main()
