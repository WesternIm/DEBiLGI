"""Что стоит перед вопросом внутри реплики: «скажи, где…» просит ответа, «не знаю, где…» нет.
Кто из них просит, здесь не написано, а сосчитано: как часто люди ставят «?» в конце реплики,
которая так начата. Считаются последние слова перед вопросом, одно, два и три: решает самое
длинное начало, которое встречалось («хочу узнать, где» как всякое «… узнать, где»). Длинное
пишется, только если говорит другое, чем короткое.
Какие слова спрашивают, сосчитано тоже: ими чаще прочих открыты реплики, которые кончаются «?»,
и отвечают на них по делу (books/expects.ru.json).
    python scripts/offline/learnt/leads.py books/leads.ru.json <папка с данными>"""
import collections
import functools
import glob
import gzip
import json
import re
import sys

import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()
LEAST, FAR, ANOTHER, MOST = 8, 2, .05, 3
START = "^"
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def lines(folder):
    for path in sorted(glob.glob(f"{folder}/talk/talk2_ru_*.json.gz")):
        for row in gzip.open(path, "rt"):
            yield from json.loads(row)["turns"][:-1]


def askers(said):
    """Слова, которыми спрашивают: открывая реплику, зовут «?» вдвое чаще обычного и дальше в
    реплике тоже зовут его чаще, а сами перед таким же словом стоят редко (это уже вводные)."""
    met, asked, after, closed, before = (collections.Counter() for _ in range(5))
    for line in said:
        words, ends = WORD.findall(line.casefold()), line.rstrip().endswith("?")
        met.update(words[:1])
        asked.update(words[:1] if ends else ())
        before.update([tuple(words[:2])] if len(words) > 1 else ())
        for word in set(words[1:4]):
            after[word] += 1
            closed[word] += ends
    usual = sum(asked.values()) / sum(met.values())
    later = sum(closed.values()) / sum(after.values())
    ask = {w for w, n in met.items() if n >= 60 and asked[w] / n > FAR * usual
           and closed[w] / max(1, after[w]) > 1.3 * later}
    leads = collections.Counter()
    for (first, second), n in before.items():
        leads[first] += n if second in ask else 0
    often = sum(leads.values()) / sum(before.values())
    return {w for w in ask if leads[w] / met[w] < 1.5 * often}


def place(words, ask):
    """Где в начале реплики стоит слово, которым спрашивают, если перед ним что-то есть;
    предлог перед ним спрашивает вместе с ним («над кем»)."""
    at = next((i for i, w in enumerate(words[:MOST + 1]) if w in ask), None)
    if at and before(words[at - 1]):
        at -= 1
    return at or None


@functools.lru_cache(maxsize=None)
def before(word):
    return any("PREP" in p.tag for p in MORPH.parse(word)[:1])


def count(said, ask):
    told = collections.defaultdict(lambda: [0, 0])
    for line in said:
        words = WORD.findall(line.casefold())
        if len(line) <= 120 and (at := place(words, ask)):
            lead = [START, *words[:at]]  # («скажи, где» зовёт ответа, «ты ещё скажи, где» нет)
            for k in range(1, len(lead) + 1):
                if lead[-k:] == [START]:
                    continue
                row = told[" ".join(lead[-k:])]
                row[0] += line.rstrip().endswith("?")
                row[1] += 1
    told = {lead: v for lead, v in told.items() if v[1] >= LEAST}
    # (и как часто за таким началом вообще идёт вопрос: за «интересно» часто, за «нет» редко)
    met = collections.Counter()
    for line in said:
        words = WORD.findall(line.casefold()) if len(line) <= 120 else ()
        for at in range(1, min(MOST, len(words) - 1) + 1):
            lead = [START, *words[:at]]
            met.update(" ".join(lead[-k:]) for k in range(1, at + 2))
    told = {lead: [*v, round(v[1] / max(met[lead], v[1]), 3)] for lead, v in told.items()}

    def shorter(lead):
        words = lead.split()[1:]
        while words and " ".join(words) not in told:
            words = words[1:]
        return told.get(" ".join(words))

    return {lead: v for lead, v in told.items() if (less := shorter(lead)) is None or abs(
        v[0] / v[1] - less[0] / less[1]) > ANOTHER or abs(v[2] - less[2]) > ANOTHER}


def share(told, words):
    words = [START, *words]
    for k in range(len(words), 0, -1):
        if (row := told.get(" ".join(words[-k:]))):
            return row[0] / row[1]
    return None


def draws(told, words):
    words = [START, *words]
    return next((told[key][2] for k in range(len(words), 0, -1)
                 if (key := " ".join(words[-k:])) in told), 0)


if __name__ == "__main__":
    said = list(lines(sys.argv[2]))
    ask = askers(said)
    print(sorted(ask))
    tried = count(said[::2], ask)
    rows = []
    for line in said[1::2]:
        words = WORD.findall(line.casefold())
        if len(line) <= 120 and (at := place(words, ask)) and (
                part := share(tried, words[:at])) is not None:
            rows.append((part, line.rstrip().endswith("?")))
    print("вопросов среди них", round(sum(a for _, a in rows) / len(rows), 3), len(rows))
    for low, high in ((0, .1), (.1, .2), (.2, .3), (.3, .45), (.45, .6), (.6, 1.01)):
        these = [a for p, a in rows if low <= p < high]
        print(low, high, "реплик", len(these), "с «?»", round(sum(these) / max(1, len(these)), 3))
    told = count(said, ask)
    json.dump({"ask": sorted(ask), "leads": dict(sorted(told.items()))}, open(sys.argv[1], "w"),
              ensure_ascii=False, separators=(",", ":"))
    print(len(told))
    for lead in ("скажи", "подскажи", "хочу узнать", "не подскажешь", "интересно", "объясни мне",
                 "можно узнать", "не знаю", "не пойму", "я знаю", "ты ещё скажи", "напомни",
                 "покажи", "расскажите", "думаю", "вопрос", "главное", "мне надо знать",
                 "понятно", "спроси", "помнишь", "забыл", "нет", "это", "прости", "там", "а", "привет", "боюсь"):
        print(lead, share(told, lead.split()) and round(share(told, lead.split()), 2),
              draws(told, lead.split()), end="; ")
