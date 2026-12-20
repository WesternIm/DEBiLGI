"""A bench of word images (Я7, ``DEBILGI_THOUGHT_IMAGE``): does the agent tell what a word it
was never told about may be, from where the word stands, and keep quiet when it cannot?

The world: people of a chat speak of drinks, fruit, animals, tools and sports in ordinary
lines («Петя наливает компот в кружку», «Оля кормит козу во дворе»), and now and then say what
a thing is («Сок — это напиток»). A task hides what one word is and asks the agent to guess it
from its image (``word_images``), the words like it and what those were said to be
(``image_guess``). Kinds of task:

* ``many``: the word with all its lines (several places);
* ``one``: the word in one line that tells («наливает X в кружку»);
* ``web``: the word in one line no word said to be anything takes («заваривает X в чайнике»):
  only words like *those* words reach the kind (a second hop);
* ``shared``: the word in one line every kind takes («покупает X в магазине»): no guess;
* ``generic``: a new word only ever loved («Я люблю плед»): no guess.

A guess of the right kind is right; a guess of another kind, or any guess where none can be
told, is wrong; no guess where one could be told is silent. ``--set seed`` instead hides, one
at a time, every word people of a real chat (``--seed-db``) said what it is, and guesses it from
the rest of that chat.

Usage::
    DEBILGI_THOUGHT_LANGUAGE=1 DEBILGI_THOUGHT_IMAGE=1 python scripts/offline/thought_image_bench.py
        [--per-kind 40] [--seed 7] [--no-web] [--set world|seed --seed-db PATH]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from debilgi.language.semantic_graph import (  # noqa: E402
    image_guess,
    read_thoughts,
    thought_kinds,
    word_images,
)

# test data: the kinds of the bench's world, their words (nominative, accusative), the lines
# that tell the kind and the lines any kind may take
WORLD = {
    "напиток": (
        (("Сок", "сок"), ("Чай", "чай"), ("Кофе", "кофе"), ("Квас", "квас"),
         ("Компот", "компот"), ("Морс", "морс"), ("Лимонад", "лимонад"), ("Кефир", "кефир")),
        ("{n} пьёт {a} утром.", "{n} наливает {a} в кружку.", "{n} пьёт {a} за обедом."),
    ),
    "фрукт": (
        (("Яблоко", "яблоко"), ("Груша", "грушу"), ("Банан", "банан"), ("Апельсин", "апельсин"),
         ("Персик", "персик"), ("Слива", "сливу"), ("Абрикос", "абрикос"),
         ("Мандарин", "мандарин")),
        ("{n} ест {a} на кухне.", "{n} моет {a} под краном.", "{n} срывает {a} в саду."),
    ),
    "животное": (
        (("Собака", "собаку"), ("Кошка", "кошку"), ("Лошадь", "лошадь"), ("Корова", "корову"),
         ("Коза", "козу"), ("Кролик", "кролика"), ("Овца", "овцу"), ("Свинья", "свинью")),
        ("{n} кормит {a} во дворе.", "{n} гладит {a} вечером.", "{N} спит в сарае."),
    ),
    "инструмент": (
        (("Молоток", "молоток"), ("Пила", "пилу"), ("Отвёртка", "отвёртку"),
         ("Лопата", "лопату"), ("Топор", "топор"), ("Дрель", "дрель"), ("Рубанок", "рубанок"),
         ("Напильник", "напильник")),
        ("{n} берёт {a} в гараже.", "{n} держит {a} в руке.", "{n} точит {a} в гараже."),
    ),
    "спорт": (
        (("Футбол", "футбол"), ("Хоккей", "хоккей"), ("Теннис", "теннис"),
         ("Волейбол", "волейбол"), ("Баскетбол", "баскетбол"), ("Бокс", "бокс"),
         ("Регби", "регби"), ("Гандбол", "гандбол")),
        ("{n} играет в {a} по субботам.", "{n} смотрит {a} по телевизору.",
         "{n} играет в {a} во дворе."),
    ),
}
SHARED = ("{n} покупает {a} в магазине.", "{n} любит {a}.")
GENERIC = (("Плед", "плед"), ("Зонт", "зонт"), ("Шарф", "шарф"), ("Ковёр", "ковёр"),
           ("Пазл", "пазл"), ("Глобус", "глобус"))
# words nobody said what they are, met in the telling lines of a kind and in lines of their own
# that no word said to be anything takes; a ``web`` task's word stands only in such a line, and
# only a second hop, through these words, reaches the kind
WEB = {
    "напиток": ((("Какао", "какао"), ("Цикорий", "цикорий"), ("Кисель", "кисель")),
                "{n} заваривает {a} в чайнике.",
                (("Отвар", "отвар"), ("Глинтвейн", "глинтвейн"), ("Пунш", "пунш"))),
    "животное": ((("Хомяк", "хомяка"), ("Попугай", "попугая"), ("Канарейка", "канарейку")),
                 "{n} выпускает {a} из клетки.",
                 (("Щегол", "щегла"), ("Морская свинка", "морскую свинку"),
                  ("Шиншилла", "шиншиллу"))),
}
PEOPLE = ("Петя", "Ваня", "Дима", "Олег", "Антон", "Оля", "Катя", "Лена", "Аня", "Таня")
KINDS = ("many", "one", "web", "shared", "generic")


def world_lines(rng: random.Random, per_word: int = 6) -> tuple[list, dict]:
    """The chat of the world: lines about each word, and «X — это Y» said by two people each.
    Returns (lines, word → its own lines)."""
    lines, own = [], {}
    for kind, (words, telling) in WORLD.items():
        for nominative, accusative in words:
            mine = []
            for _ in range(per_word):
                template = rng.choice(telling) if rng.random() < 0.7 else rng.choice(SHARED)
                mine.append(template.format(n=rng.choice(PEOPLE), a=accusative, N=nominative))
            own[nominative.lower()] = mine
            lines += mine
            lines += [f"{nominative} — это {kind}." for _ in range(2)]
    for kind, (unsaid, own_line, _) in WEB.items():
        telling = WORLD[kind][1]
        for nominative, accusative in unsaid:
            for _ in range(per_word // 2):
                for template in (rng.choice(telling), own_line):
                    lines.append(template.format(n=rng.choice(PEOPLE), a=accusative,
                                                 N=nominative))
    rng.shuffle(lines)
    return lines, own


def _read(lines) -> list:
    found = []
    for line in lines:
        found.extend(read_thoughts(line, perspective="other"))
    return found


def make_task(rng: random.Random, kind: str, own: dict) -> dict:
    if kind == "generic":
        nominative, accusative = rng.choice(GENERIC)
        return {"kind": kind, "word": nominative.lower(), "expected": None,
                "lines": [SHARED[1].format(n=rng.choice(PEOPLE), a=accusative)]}
    if kind == "web":
        world_kind = rng.choice(tuple(WEB))
        _, own_line, targets = WEB[world_kind]
        nominative, accusative = rng.choice(targets)
        return {"kind": kind, "word": nominative.lower(), "expected": world_kind,
                "lines": [own_line.format(n=rng.choice(PEOPLE), a=accusative)]}
    world_kind = rng.choice(tuple(WORLD))
    words, telling = WORLD[world_kind]
    nominative, accusative = rng.choice(words)
    word = nominative.lower()
    if kind == "many":
        lines = own[word]
    elif kind == "one":
        lines = [rng.choice(telling).format(n=rng.choice(PEOPLE), a=accusative, N=nominative)]
    else:
        lines = [SHARED[0].format(n=rng.choice(PEOPLE), a=accusative)]
    return {"kind": kind, "word": word, "expected": world_kind if kind != "shared" else None,
            "lines": lines}


def score(guess, expected) -> str:
    if guess is None:
        return "right" if expected is None else "silent"
    return "right" if guess.kind == expected else "wrong"


def run_world(args) -> dict:
    rng = random.Random(args.seed)
    lines, own = world_lines(rng)
    thoughts = _read(lines)
    result: Counter = Counter()
    shown = []
    for kind in KINDS:
        for _ in range(args.per_kind):
            task = make_task(rng, kind, own)
            word = task["word"]
            # the rest of the chat: without the word's own lines and without what it is
            rest = [t for t in thoughts if word not in {
                d.argument.head.lemma for d in t.dependencies}]
            images = word_images(rest)
            kinds = thought_kinds(rest)
            places = word_images(_read(task["lines"])).get(word, Counter())
            guess = image_guess(places, images, kinds, exclude={word}, web=not args.no_web)
            verdict = score(guess, task["expected"])
            result[f"{kind}:{verdict}"] += 1
            result[verdict] += 1
            if len(shown) < args.show and verdict != "right":
                shown.append({**task, "guess": guess and guess.kind})
    return {"set": "world", "web": not args.no_web, **dict(sorted(result.items())),
            "not_right": shown}


def run_seed(args) -> dict:
    connection = sqlite3.connect(args.seed_db)
    lines = [json.loads(row[0]).get("content") or "" for row in connection.execute(
        "SELECT payload_json FROM events WHERE event_type='MESSAGE_CREATED'")]
    thoughts = _read(line for line in lines if line.strip())
    kinds = thought_kinds(thoughts)
    images = word_images(thoughts)
    result: Counter = Counter()
    examples = []
    for word, said in sorted(kinds.items()):
        places = images.get(word)
        if not places:
            result["no_image"] += 1
            continue
        others = {w: k for w, k in kinds.items() if w != word}
        guess = image_guess(places, {w: i for w, i in images.items() if w != word}, others,
                            exclude={word}, web=not args.no_web)
        if guess is None:
            result["silent"] += 1
        else:
            verdict = "right" if guess.kind in said else "wrong"
            result[verdict] += 1
            examples.append({"word": word, "said": dict(said), "guess": guess.kind,
                             "from": guess.words, verdict: True})
    return {"set": "seed", "words_said_what_they_are": len(kinds), "web": not args.no_web,
            **dict(result), "guesses": examples[:args.show * 5]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-kind", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--show", type=int, default=3)
    parser.add_argument("--no-web", action="store_true", help="only the first hop")
    parser.add_argument("--set", choices=("world", "seed"), default="world")
    parser.add_argument("--seed-db", type=Path)
    args = parser.parse_args()
    report = run_world(args) if args.set == "world" else run_seed(args)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
