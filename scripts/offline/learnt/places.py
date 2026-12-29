"""Чему в строке слово служит: к какому делу и на каком месте. Учится на живых строках, которые
агент сам прочёл без сомнений: каждый знак, что тянул слово на верное место, тяжелеет, что тянул
мимо, легчает (усреднённый перцептрон по знакам из language/by_places.py). Правил и чужих разборов
нет. Пишет books/places.ru.json: знак → вес.
    python scripts/offline/learnt/places.py read <папка с данными> k n строки.json
    python scripts/offline/learnt/places.py teach books/places.ru.json строки*.json"""
import collections
import gzip
import json
import random
import re
import sys

from debilgi.language.by_places import ELSE, WHAT, WHO, look, seen, ways

SOURCES = ("wiki_ru_1", "wiki_ru_2", "books_ru_0", "code_ru_1",
           "talk/talk2_ru_1", "talk/talk2_ru_2")
PLACE = {"subject": WHO, "direct_object": WHAT}
APART = {"unread", "predicate_complement", "action_complement", "time", "condition", "content"}
PASSES, FASTER, LEAST = 5, 1.0, 0.3
OFTEN = 4


def live_lines(folder, each):
    pick, lines = random.Random(9), []
    for name in SOURCES:
        told = []
        with gzip.open(f"{folder}/{name}.json.gz", "rt") as rows:
            for row, _ in zip(rows, range(12000), strict=False):
                row = json.loads(row)
                text = row.get("text") or "\n".join(row.get("turns") or (row["q"], row["a"]))
                said = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text[:20000])
                        if 3 <= len(s.split()) <= 20 and re.search("[а-яё]{3}", s)
                        and not re.search(r"[<>{}\[\]|_=`$]", s)]
                told += pick.sample(said, min(len(said), 2))
        pick.shuffle(told)
        lines += told[:each]
    return lines


def read(folder, k, n, out):
    from debilgi.config import apply_thought_profile
    apply_thought_profile()
    from debilgi.language import by_places
    from debilgi.language.semantic_graph import read_thoughts

    by_places.weights = dict  # (it learns from what it reads without this book)
    told = []
    for line in live_lines(folder, 3000)[k::n]:
        if thoughts := read_thoughts(line):
            told.append((line, [(t.predicate.surface.casefold(), t.predicate.lemma, [(
                d.role, d.argument.head.surface.casefold(), d.argument.preposition,
                [m.surface.casefold() for m in (*d.argument.modifiers, *d.argument.postmodifiers)])
                for d in t.dependencies]) for t in thoughts]))
    json.dump(told, open(out, "w"), ensure_ascii=False)


def examples(paths):
    for path in paths:
        for text, thoughts in json.load(open(path)):
            line, own = seen(text), {}

            def only(word, among, line=line):
                at = [i for i in among if line.low[i] == word]
                return at[0] if len(at) == 1 else None

            for doing, _, places in thoughts:
                to = only(doing, line.doings)
                if to is None:
                    continue
                inner = next((x for role, word, *_ in places if role == "action_complement"
                              and (x := only(word, line.doings)) is not None), to)
                for role, word, _, more in places:
                    if role in APART:
                        continue
                    if (at := only(word, range(len(line.low)))) is not None:
                        own[at] = (to if role == "subject" else inner, PLACE.get(role, ELSE))
                    for one in more:
                        if (at := only(one, range(len(line.low)))) is not None:
                            own.setdefault(at, None)
            for at, one in enumerate(line.looks):
                if not one.thing:
                    continue
                if own and at and at not in own and line.looks[at - 1].part in {
                        "noun", "pronoun", "number"} and "genitive" in one.cases:
                    own[at] = None  # («ставки банка»: of the word before it)
                if at in own:
                    yield list(ways(line, at)), own[at]


def place_names(paths):
    """Как зовётся место слова с таким предлогом или в таком падеже: чаще всего в прочитанном."""
    met = collections.defaultdict(collections.Counter)
    for path in paths:
        for _, thoughts in json.load(open(path)):
            for _, _, places in thoughts:
                for role, word, by, _ in places:
                    cases = look(word).cases if word and " " not in word else ()
                    if role in APART or role in PLACE or by is None and len(cases) != 1:
                        continue
                    met[by or "=" + next(iter(cases))][role] += 1
    return {key: said.most_common(1)[0][0] for key, said in sorted(met.items())
            if sum(said.values()) >= OFTEN and said.most_common(1)[0][1] > sum(said.values()) / 2}


def teach(out, paths):
    known, order = list(examples(paths)), random.Random(1)
    now, sums, step = collections.defaultdict(float), collections.defaultdict(float), 1

    def move(signs, by):
        for sign in signs:
            now[sign] += by
            sums[sign] += by * step

    for turn in range(PASSES):
        order.shuffle(known)
        missed = 0
        for options, right in known:
            step += 1
            true = next((s for place, s in options if place == right), None)
            if true is None:
                continue
            place, signs = max(options, key=lambda o: sum(now.get(s, 0) for s in o[1]) + (
                FASTER if o[0] != right else 0))
            if place != right:
                missed += 1
                move(true, 1)
                move(signs, -1)
        print(f"проход {turn}: мимо {missed / len(known):.1%} из {len(known)}")
    book = {s: round(w - sums[s] / step, 1) for s, w in now.items()}
    book = {s: w for s, w in sorted(book.items()) if abs(w) >= LEAST}
    json.dump(book, open(out, "w"), ensure_ascii=False, separators=(",", ":"))
    names = place_names(paths)
    json.dump(names, open(out.replace("places", "place_names"), "w"), ensure_ascii=False, indent=0)
    print(len(book), "знаков,", len(names), "названий мест")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        teach(sys.argv[2], sys.argv[3:])
