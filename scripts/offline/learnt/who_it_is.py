"""Кто такой «он»: учится на новостях, где люди отметили, кто есть кто (RuCoCo), и только на весе
примет. Пятая часть текстов остаётся для проверки, половина её для доверия.
    python scripts/offline/learnt/who_it_is.py rucoco-train.zip books/who_it_is.ru.json.gz"""
import bisect
import collections
import gzip
import json
import math
import multiprocessing
import random
import sys
import zipfile

from debilgi.language.who_it_is import STANDS, Text, shares

PASSES, STEP, LEAST, BINS = 6, .15, .02, 10
# News hardly ever has two such words by one doing («она подарила ей»), so how loud the ties
# object can't be learnt there: louder by 1 to 9 changes nothing on news, and this much settles a
# plain line.
OBJECTION = 5


def marked(told):
    """The text, and for each word of it that heads what people marked, which one it is."""
    text = Text(told["text"])
    whose = {}
    for number, spans in enumerate(told["entities"]):
        for start, end in spans:
            here = [i for i in range(bisect.bisect_left(text.starts, start),
                                     bisect.bisect_left(text.starts, end))
                    if text.words[i].mark == "w"] if end - start < 200 else []
            head = next((i for i in here if text.looks[i].things), None)
            if head is not None:
                whose[head] = number
                forms = {(f.kind, f.case) for f in text.looks[head].things}
                for i in here:
                    if i > head and text.words[i].text[0].isupper() and any(
                            (f.kind, f.case) in forms for f in text.looks[i].things):
                        whose.setdefault(i, number)
            if len(here) == 1:
                whose.setdefault(here[0], number)
    return text, whose


def walk(text, whose, worth=None):
    """From the first word to the last: by the marks while he learns, by his own guesses after."""
    held = {}
    for at in text.stands():
        those = text.before(at, held)
        right = []
        if at in whose:
            names = {text.name(f.lemma) for i in range(max(0, at - 250), at)
                     if whose.get(i) == whose[at] for f in text.looks[i].things}
            right = [one.lemma in names for one in those]
        likely = shares(text, at, those, worth) if worth is not None and those else None
        if likely:
            held[at] = those[max(range(len(those)), key=likely.__getitem__)].lemma
        elif worth is None and any(right):
            held[at] = those[right.index(True)].lemma
        if at in whose:
            hints = [text.hints(at, one, n) for n, one in enumerate(those)] if worth is None else ()
            yield text.low[at], hints, right, likely


def lessons_of(told):
    text, whose = marked(told)
    return [(hints, right) for _, hints, right, _ in walk(text, whose) if any(right)
            and not all(right)]


def learn(lessons):
    """The right one is raised over the others, by as much as he was unsure of it."""
    worth, moved = collections.defaultdict(float), collections.defaultdict(lambda: 1e-6)
    total, steps = collections.defaultdict(float), 0
    shuffled = random.Random(2)
    for _ in range(PASSES):
        shuffled.shuffle(lessons)
        for hints, right in lessons:
            steps += 1
            sums = [sum(worth[h] for h in one) for one in hints]
            top = max(sums)
            raised = [math.exp(s - top) for s in sums]
            whole, good = sum(raised), sum(r for r, ok in zip(raised, right, strict=True) if ok)
            for one, r, ok in zip(hints, raised, right, strict=True):
                push = (r / good if ok else 0.0) - r / whole
                if abs(push) < .01:
                    continue
                for h in one:
                    moved[h] += push * push
                    by = STEP * push / math.sqrt(moved[h])
                    worth[h] += by
                    total[h] += steps * by
    return {h: w - total[h] / (steps + 1) for h, w in worth.items()}


def tried(job):
    told, worth = job
    text, whose = marked(told)
    return [("many" if STANDS[low][0] == "plural" else "one", max(likely or [0]),
             bool(right) and right[likely.index(max(likely))],
             bool(right) and right[0], any(right))
            for low, _, right, likely in walk(text, whose, worth)]


def main(source, out):
    with zipfile.ZipFile(source) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".json") and "MACOSX" not in n)
        texts = [json.loads(z.read(n)) for n in names]
    random.Random(1).shuffle(texts)
    cut, half = len(texts) * 4 // 5, len(texts) * 9 // 10
    with multiprocessing.Pool(4) as pool:
        lessons = [one for told in pool.imap(lessons_of, texts[:cut], 20) for one in told]
        worth = {h: round(w, 3) for h, w in learn(lessons).items() if abs(w) >= LEAST}
        worth["beside|together"] = worth.get("beside|together", 0) - OBJECTION
        seen = [one for told in pool.imap(tried, [(t, worth) for t in texts[cut:half]], 20)
                for one in told]
        exam = [one for told in pool.imap(tried, [(t, worth) for t in texts[half:]], 20)
                for one in told]
    trust = []
    for n in range(BINS):
        here = [ok for _, sure, ok, _, _ in seen if min(BINS - 1, int(sure * BINS)) == n]
        trust.append(max(trust[-1] if trust else 0, round((sum(here) + 1) / (len(here) + 4), 2)))
    print("lessons", len(lessons), "hints", len(worth), "trust", trust)
    for kind in ("one", "many"):
        here = [e for e in exam if e[0] == kind]
        print(kind, len(here), *(f"{name} {sum(e[n] for e in here) / len(here):.3f}" for name, n in (
            ("right", 2), ("nearest", 3), ("could", 4))))
    exam.sort(key=lambda e: -e[1])
    print("by sureness", [round(sum(e[2] for e in exam[i * len(exam) // 5:(i + 1) * len(exam) // 5])
                                / (len(exam) // 5), 2) for i in range(5)])
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps({"worth": worth, "trust": trust}, ensure_ascii=False).encode())


if __name__ == "__main__":
    main(*sys.argv[1:])
